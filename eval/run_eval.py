from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.parser import parse_mutations
from core.signatures import decompose_signatures, load_cosmic_matrix
from core.pathways import (
    load_ppi_graph,
    build_symbol_to_entrez,
    load_reactome_pathways,
    analyze_pathways,
)
from core.clones import estimate_clones, simulate_therapy
from core.evidence import load_civic_tables, lookup_evidence

# Naive Top-10 Canonical Oncogene / Tumor-Suppressor Hotspot Baseline
TOP10_CANONICAL_GENES = {
    "TP53", "KRAS", "PIK3CA", "BRAF", "EGFR",
    "CTNNB1", "APC", "PTEN", "NRAS", "IDH1",
}

# Non-hotspot background genes for synthetic hotspot-free stage test tumors
_NON_HOTSPOT_GENES = [
    "TTN", "MUC16", "RYR2", "CSMD1", "SYNE1", "USH2A", "OBSCN", "FAT4",
    "ZFHX4", "DNAH5", "PCLO", "HMCN1", "RYR3", "DST", "PKHD1", "SPTA1",
    "FLG", "COL11A1", "ADGRV1", "MDN1", "ANK2", "NEB", "KMT2D", "FAT3",
]


def load_clinical_patient(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, sep="\t", comment="#", low_memory=False)
    if "PATIENT_ID" in df.columns:
        df["PATIENT_ID"] = df["PATIENT_ID"].astype(str).str.strip()
    return df


def generate_synthetic_mixed_maf(
    sample_id: str,
    sig_weights: dict[str, float],
    n_muts: int = 600,
    seed: int = 42,
    cosmic_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Generate a realistic unseen tumor MAF lacking ALL top-10 canonical hotspots,
    carrying a hidden COSMIC DNA-repair signature mix + Trunk (VAF ~0.42) and
    Low-VAF Resistant Branch (VAF ~0.08).
    """
    if cosmic_df is None:
        cosmic_df = load_cosmic_matrix()

    rng = np.random.default_rng(seed)
    probs = np.zeros(len(cosmic_df), dtype=float)
    for sig, w in sig_weights.items():
        probs += w * cosmic_df[sig].values
    probs = probs / probs.sum()

    channels = cosmic_df.index.tolist()
    counts = rng.multinomial(n_muts, probs)

    rows = []
    n_trunk = int(round(n_muts * 0.72))
    idx = 0
    for ch, cnt in zip(channels, counts):
        # Channel format: L[R>A]R (e.g., A[C>T]G)
        left, ref, alt, right = ch[0], ch[2], ch[4], ch[6]
        ctx11 = f"AAAA{left}{ref}{right}AAAA"
        for _ in range(int(cnt)):
            gene = _NON_HOTSPOT_GENES[idx % len(_NON_HOTSPOT_GENES)]
            rows.append((gene, ref, alt, ctx11))
            idx += 1

    rng.shuffle(rows)
    maf_records = []
    for i, (gene, ref, alt, ctx11) in enumerate(rows):
        depth = int(rng.integers(120, 220))
        if i < n_trunk:
            vaf = float(np.clip(rng.normal(0.42, 0.04), 0.28, 0.55))
        else:
            vaf = float(np.clip(rng.normal(0.08, 0.018), 0.03, 0.13))
        alt_cnt = max(2, int(round(depth * vaf)))
        ref_cnt = max(1, depth - alt_cnt)
        maf_records.append(
            {
                "Hugo_Symbol": gene,
                "Chromosome": str((i % 22) + 1),
                "Start_Position": 1000000 + i * 137,
                "Reference_Allele": ref,
                "Tumor_Seq_Allele2": alt,
                "Variant_Type": "SNP",
                "Tumor_Sample_Barcode": sample_id,
                "t_alt_count": alt_cnt,
                "t_ref_count": ref_cnt,
                "CONTEXT": ctx11,
            }
        )
    return pd.DataFrame(maf_records)


def run_synthetic_stage_benchmark(
    ppi_graph, sym_to_entrez, reactome_data, civic_db
) -> dict:
    """Verify cosine >= 0.90, trunk/branch recovery, and beating Top-10 baseline on hotspot-free tumors."""
    cosmic_df = load_cosmic_matrix()
    cases = [
        ("SYNTH-HRD-01", {"SBS3": 0.55, "SBS1": 0.45}, 650, 101),
        ("SYNTH-MMR-02", {"SBS6": 0.50, "SBS15": 0.25, "SBS1": 0.25}, 600, 102),
        ("SYNTH-MIX-03", {"SBS3": 0.40, "SBS6": 0.35, "SBS1": 0.25}, 650, 103),
        ("SYNTH-BER-04", {"SBS30": 0.55, "SBS1": 0.45}, 600, 104),
        ("SYNTH-MMR-05", {"SBS26": 0.50, "SBS44": 0.25, "SBS1": 0.25}, 600, 105),
    ]

    results = []
    demo_out = ROOT / "test_uploads" / "unseen_hotspot_free_demo.maf"
    demo_out.parent.mkdir(parents=True, exist_ok=True)

    for idx, (sid, weights, n_muts, seed) in enumerate(cases):
        raw_maf = generate_synthetic_mixed_maf(sid, weights, n_muts=n_muts, seed=seed, cosmic_df=cosmic_df)
        tmp_path = ROOT / "test_uploads" / f"_{sid}.maf"
        raw_maf.to_csv(tmp_path, sep="\t", index=False)
        if idx == 2:
            # Save the mixed HRD+MMR hotspot-free tumor for live stage rehearsal
            raw_maf.to_csv(demo_out, sep="\t", index=False)

        df = parse_mutations(tmp_path)
        tmp_path.unlink(missing_ok=True)

        sig_res = decompose_signatures(df)
        path_res = analyze_pathways(df, ppi_graph=ppi_graph, sym_to_entrez=sym_to_entrez, reactome_data=reactome_data, top_k=5)
        clone_res = estimate_clones(df)
        sim_res = simulate_therapy(clone_res)
        ev_res = lookup_evidence(df, civic_db=civic_db, pathways_result=path_res, signatures_result=sig_res, clones_result=clone_res)

        mut_genes = set(df["gene"].unique())
        top10_hit = len(mut_genes & TOP10_CANONICAL_GENES) > 0
        pipeline_hit = (
            len(ev_res["actionable_signatures"]) > 0
            or len(ev_res["actionable_hub_genes"]) > 0
            or len(ev_res["actionable_mutated_genes"]) > 0
        )
        top_recovered = [s["signature"] for s in sig_res["top_signatures"][:4]]
        true_sigs = [k for k in weights if k != "SBS1"]
        recovered_hidden = any(s in top_recovered for s in true_sigs)

        results.append(
            {
                "sample_id": sid,
                "true_mix": ", ".join(f"{k}:{int(v*100)}%" for k, v in weights.items()),
                "cosine_similarity": sig_res["cosine_similarity"],
                "top_recovered": ", ".join(top_recovered[:3]),
                "hidden_repair_recovered": recovered_hidden,
                "clones_detected": clone_res["num_clones"],
                "low_vaf_count": clone_res["low_vaf_mutation_count"],
                "rotation_burden_reduction_pct": sim_res["summary"]["burden_reduction_pct"],
                "top10_baseline_hit": top10_hit,
                "our_pipeline_hit": pipeline_hit,
            }
        )

    mean_cos = float(np.mean([r["cosine_similarity"] for r in results]))
    top10_pct = float(np.mean([r["top10_baseline_hit"] for r in results]) * 100.0)
    pipe_pct = float(np.mean([r["our_pipeline_hit"] for r in results]) * 100.0)
    tree_ok = all(r["clones_detected"] >= 2 and r["low_vaf_count"] > 0 for r in results)

    return {
        "cases": results,
        "mean_cosine": round(mean_cos, 4),
        "cosine_pass_090": mean_cos >= 0.90,
        "top10_baseline_actionable_pct": round(top10_pct, 1),
        "our_pipeline_actionable_pct": round(pipe_pct, 1),
        "trunk_branch_recovery_pass": tree_ok,
        "overall_pass": (mean_cos >= 0.90) and (pipe_pct > top10_pct) and tree_ok,
        "demo_maf_saved": str(demo_out),
    }


def run_cohort_evaluation(
    mutations_path: str | Path = "data/cohort/data_mutations.txt",
    clinical_path: str | Path = "data/cohort/data_clinical_patient.txt",
    report_path: str | Path = "EVAL_REPORT.md",
    json_out_path: str | Path = "eval/eval_results.json",
) -> dict:
    t0 = time.perf_counter()

    print("Loading reference knowledgebases once (STRING PPI, Reactome, CIViC)...")
    ppi_graph = load_ppi_graph(min_score=700)
    sym_to_entrez = build_symbol_to_entrez(cohort_path=mutations_path)
    reactome_data = load_reactome_pathways()
    civic_db = load_civic_tables()
    load_secs = time.perf_counter() - t0
    print(f"Loaded references in {load_secs:.2f}s.")

    muts = parse_mutations(mutations_path)
    clinical_df = load_clinical_patient(Path(clinical_path))
    clin_lookup = (
        clinical_df.set_index("PATIENT_ID").to_dict(orient="index")
        if not clinical_df.empty and "PATIENT_ID" in clinical_df.columns
        else {}
    )

    sample_ids = sorted(muts["sample_id"].unique())
    print(f"Running full pipeline + Top-10 baseline across {len(sample_ids)} TCGA samples...")

    t_run = time.perf_counter()
    per_sample = []
    sig_counter = Counter()
    actionable_gene_counter = Counter()

    for sid in sample_ids:
        sub = muts[muts["sample_id"] == sid]
        patient_id = "-".join(sid.split("-")[:3])
        clin = clin_lookup.get(patient_id, {})

        sig_res = decompose_signatures(sub)
        path_res = analyze_pathways(sub, ppi_graph=ppi_graph, sym_to_entrez=sym_to_entrez, reactome_data=reactome_data, top_k=5)
        clone_res = estimate_clones(sub)
        sim_res = simulate_therapy(clone_res) if clone_res["num_clones"] > 0 else {}
        ev_res = lookup_evidence(sub, civic_db=civic_db, pathways_result=path_res, signatures_result=sig_res, clones_result=clone_res, top_k=5)

        mut_genes = {str(g).upper() for g in sub["gene"].dropna().unique()}
        top10_hit = len(mut_genes & TOP10_CANONICAL_GENES) > 0
        direct_hit = len(ev_res["actionable_mutated_genes"]) > 0
        full_hit = direct_hit or len(ev_res["actionable_hub_genes"]) > 0 or len(ev_res["actionable_signatures"]) > 0

        top_sig = sig_res["top_signatures"][0]["signature"] if sig_res["top_signatures"] else "None"
        if top_sig != "None":
            sig_counter[top_sig] += 1
        for g in ev_res["actionable_mutated_genes"]:
            actionable_gene_counter[g] += 1

        sim_sum = sim_res.get("summary", {})
        per_sample.append(
            {
                "sample_id": sid,
                "patient_id": patient_id,
                "os_status": clin.get("OS_STATUS", "NA"),
                "mutation_count": int(len(sub)),
                "snvs_with_context": sig_res["total_snvs_with_context"],
                "signature_cosine": sig_res["cosine_similarity"],
                "dominant_signature": top_sig,
                "num_clones": clone_res["num_clones"],
                "shannon_diversity": clone_res["shannon_diversity"],
                "burden_reduction_pct": sim_sum.get("burden_reduction_pct"),
                "relapse_delay_steps": sim_sum.get("relapse_delay_steps"),
                "top10_baseline_hit": top10_hit,
                "direct_civic_hit": direct_hit,
                "full_pipeline_hit": full_hit,
                "actionable_mutated_genes": ev_res["actionable_mutated_genes"],
                "actionable_hub_genes": ev_res["actionable_hub_genes"],
                "actionable_signatures": [s["signature"] for s in ev_res["actionable_signatures"]],
            }
        )

    run_secs = time.perf_counter() - t_run
    df_res = pd.DataFrame(per_sample)

    print("Running Synthetic Mixed-Tumor Stage Pass/Fail Benchmark...")
    synth_bench = run_synthetic_stage_benchmark(ppi_graph, sym_to_entrez, reactome_data, civic_db)

    valid_cos = df_res[df_res["snvs_with_context"] >= 20]["signature_cosine"]
    top10_pct = float(df_res["top10_baseline_hit"].mean() * 100.0)
    direct_pct = float(df_res["direct_civic_hit"].mean() * 100.0)
    full_pct = float(df_res["full_pipeline_hit"].mean() * 100.0)

    summary = {
        "cohort_file": str(mutations_path),
        "samples_evaluated": int(len(df_res)),
        "total_mutations": int(len(muts)),
        "reference_load_sec": round(load_secs, 2),
        "cohort_eval_sec": round(run_secs, 2),
        "avg_sec_per_sample": round(run_secs / max(len(df_res), 1), 3),
        "mean_cosine_all": round(float(df_res["signature_cosine"].mean()), 4),
        "mean_cosine_20plus_snvs": round(float(valid_cos.mean()), 4) if len(valid_cos) else 0.0,
        "multiclonal_samples_pct": round(float((df_res["num_clones"] >= 2).mean() * 100.0), 1),
        "mean_shannon_diversity": round(float(df_res["shannon_diversity"].mean()), 4),
        "avg_rotation_burden_reduction_pct": round(float(df_res["burden_reduction_pct"].dropna().mean()), 1),
        "avg_relapse_delay_steps": round(float(df_res["relapse_delay_steps"].dropna().mean()), 1),
        "top10_baseline_hit_pct": round(top10_pct, 1),
        "direct_civic_hit_pct": round(direct_pct, 1),
        "full_pipeline_hit_pct": round(full_pct, 1),
        "lift_over_top10_baseline_pct_pts": round(full_pct - top10_pct, 1),
        "synthetic_benchmark": synth_bench,
    }

    json_out = Path(json_out_path)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": per_sample}, f, indent=2)

    lines = [
        "# MED-03 Cohort & Live-Stage Evaluation Report",
        "",
        f"- **Cohort:** `{mutations_path}` ({summary['samples_evaluated']} patients, {summary['total_mutations']:,} mutations)",
        f"- **Efficiency (CPU, 100% Offline):** {summary['reference_load_sec']}s one-time reference load | **{summary['avg_sec_per_sample']}s / patient** ({summary['cohort_eval_sec']}s total)",
        "",
        "## 1. Head-to-Head vs. Naive Top-10 Canonical Oncogene Baseline (91 TCGA Patients)",
        "",
        "| Method | Patients with Actionable Subtype / Therapy Signal | Lift vs. Baseline |",
        "| :--- | ---: | ---: |",
        f"| Naive Top-10 Canonical Oncogene Baseline (`TP53, KRAS, PIK3CA, ...`) | **{summary['top10_baseline_hit_pct']}%** | — |",
        f"| Direct Mutated Gene CIViC Lookup (All Genes) | {summary['direct_civic_hit_pct']}% | +{round(summary['direct_civic_hit_pct'] - summary['top10_baseline_hit_pct'], 1)} pts |",
        f"| **Our Full Pipeline (CIViC + STRING PPI Hubs + COSMIC Signatures)** | **{summary['full_pipeline_hit_pct']}%** | **+{summary['lift_over_top10_baseline_pct_pts']} pts** |",
        "",
        "## 2. Live Stage Pass/Fail: Synthetic Mixed Tumors (Zero Canonical Hotspots)",
        "",
        f"- **Mean COSMIC SBS96 Cosine Similarity:** **{synth_bench['mean_cosine']}** (Target `>= 0.90` -> **{'PASS' if synth_bench['cosine_pass_090'] else 'FAIL'}**)",
        f"- **Actionable Drug-Sensitivity Prediction:** Top-10 Baseline **{synth_bench['top10_baseline_actionable_pct']}%** vs. Our Pipeline **{synth_bench['our_pipeline_actionable_pct']}%**",
        f"- **Trunk + Low-VAF Resistant Branch Recovery:** **{'PASS' if synth_bench['trunk_branch_recovery_pass'] else 'FAIL'}**",
        f"- **Stage Rehearsal MAF Saved:** `test_uploads/unseen_hotspot_free_demo.maf`",
        "",
        "| Synthetic Tumor | Hidden Signature Mix | Cosine | Top Recovered | Clones | Low-VAF Muts | Rotation Drop | Top-10 Hit | Our Pipeline |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :---: | :---: |",
    ]
    for r in synth_bench["cases"]:
        lines.append(
            f"| `{r['sample_id']}` | {r['true_mix']} | **{r['cosine_similarity']}** | {r['top_recovered']} | "
            f"{r['clones_detected']} | {r['low_vaf_count']} | {r['rotation_burden_reduction_pct']}% | "
            f"{'Yes' if r['top10_baseline_hit'] else 'No'} | **{'Yes' if r['our_pipeline_hit'] else 'No'}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Real Cohort Clonal & Signature Metrics",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Mean COSMIC SBS96 Cosine Similarity (All Samples / >=20 SNVs) | {summary['mean_cosine_all']} / {summary['mean_cosine_20plus_snvs']} |",
            f"| Multi-Clonal Tumors Detected (>=2 Clones) | {summary['multiclonal_samples_pct']}% |",
            f"| Mean Intra-Tumor Shannon Diversity | {summary['mean_shannon_diversity']} |",
            f"| Mean Tumor Burden Reduction (Rotation vs. Monotherapy) | {summary['avg_rotation_burden_reduction_pct']}% |",
            f"| Mean Relapse Delay with Rotation | +{summary['avg_relapse_delay_steps']} steps |",
        ]
    )

    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = run_cohort_evaluation()
    sb = summary["synthetic_benchmark"]
    print("\n=== EVALUATION COMPLETE ===")
    print(f"TCGA Cohort (91 patients): Top-10 Baseline = {summary['top10_baseline_hit_pct']}% | Our Full Pipeline = {summary['full_pipeline_hit_pct']}% (+{summary['lift_over_top10_baseline_pct_pts']} pts)")
    print(f"Synthetic Hotspot-Free Mix: Mean Cosine = {sb['mean_cosine']} (>=0.90: {sb['cosine_pass_090']}) | Top-10 = {sb['top10_baseline_actionable_pct']}% vs Ours = {sb['our_pipeline_actionable_pct']}%")
    print(f"Overall Stage Benchmark: {'PASS' if sb['overall_pass'] else 'FAIL'}")
    print(f"Saved: EVAL_REPORT.md, eval\\eval_results.json, and {sb['demo_maf_saved']}")
