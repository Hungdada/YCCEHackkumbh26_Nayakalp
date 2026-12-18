from pathlib import Path
import re
import pandas as pd

# Curated etiology, molecular subtype, and drug-sensitivity rules for COSMIC v3.4 SBS signatures
COSMIC_ETIOLOGY: dict[str, dict[str, str]] = {
    "SBS1": {
        "etiology": "Spontaneous deamination of 5-methylcytosine (clock-like / age-associated)",
        "subtype": "Age-Associated Background",
        "therapy_prediction": "",
        "clinical_note": "Background aging process; not directly actionable alone.",
    },
    "SBS2": {
        "etiology": "APOBEC cytidine deaminase activity",
        "subtype": "APOBEC-Driven Replication Stress",
        "therapy_prediction": "ATR / WEE1 Inhibitors, Immune Checkpoint Inhibitors (exploratory)",
        "clinical_note": "Associated with elevated mutational burden and replication stress vulnerability.",
    },
    "SBS3": {
        "etiology": "Defective homologous recombination DNA repair (HRD / BRCA1/2)",
        "subtype": "HRD (Homologous Recombination Deficient)",
        "therapy_prediction": "PARP Inhibitors (Olaparib/Niraparib), Platinum Chemotherapy",
        "clinical_note": "Strong biomarker for PARP inhibitor and platinum sensitivity even without BRCA hotspot.",
    },
    "SBS4": {
        "etiology": "Tobacco smoking mutagen exposure",
        "subtype": "Tobacco-Mutagen High-TMB",
        "therapy_prediction": "Anti-PD-1/PD-L1 Immune Checkpoint Inhibitors",
        "clinical_note": "Correlates with high neoantigen load and immunotherapy response.",
    },
    "SBS5": {
        "etiology": "Clock-like endogenous mutational process",
        "subtype": "Endogenous Clock-Like Background",
        "therapy_prediction": "",
        "clinical_note": "Age-correlated background signature.",
    },
    "SBS6": {
        "etiology": "Defective DNA mismatch repair (dMMR / MSI-H)",
        "subtype": "dMMR / MSI-High",
        "therapy_prediction": "Anti-PD-1 / Anti-PD-L1 Immunotherapy (Pembrolizumab/Nivolumab)",
        "clinical_note": "Established biomarker for immune checkpoint blockade sensitivity.",
    },
    "SBS7a": {
        "etiology": "Ultraviolet (UV) light exposure",
        "subtype": "UV-Induced Hypermutated",
        "therapy_prediction": "Immune Checkpoint Inhibitors (Anti-PD-1 / Anti-CTLA-4)",
        "clinical_note": "High tumor mutational burden linked to immunotherapy responsiveness.",
    },
    "SBS7b": {
        "etiology": "Ultraviolet (UV) light exposure",
        "subtype": "UV-Induced Hypermutated",
        "therapy_prediction": "Immune Checkpoint Inhibitors (Anti-PD-1 / Anti-CTLA-4)",
        "clinical_note": "High tumor mutational burden linked to immunotherapy responsiveness.",
    },
    "SBS10a": {
        "etiology": "Polymerase epsilon (POLE) exonuclease domain mutation",
        "subtype": "POLE-Ultramutated",
        "therapy_prediction": "Immune Checkpoint Inhibitors (Anti-PD-1 / Anti-PD-L1)",
        "clinical_note": "Ultramutated phenotype strongly associated with checkpoint inhibitor benefit.",
    },
    "SBS10b": {
        "etiology": "Polymerase epsilon (POLE) exonuclease domain mutation",
        "subtype": "POLE-Ultramutated",
        "therapy_prediction": "Immune Checkpoint Inhibitors (Anti-PD-1 / Anti-PD-L1)",
        "clinical_note": "Ultramutated phenotype strongly associated with checkpoint inhibitor benefit.",
    },
    "SBS13": {
        "etiology": "APOBEC cytidine deaminase activity",
        "subtype": "APOBEC-Driven Replication Stress",
        "therapy_prediction": "ATR / WEE1 Inhibitors, Immune Checkpoint Inhibitors (exploratory)",
        "clinical_note": "Co-occurs with SBS2; linked to replication stress.",
    },
    "SBS14": {
        "etiology": "Concurrent POLE mutation and DNA mismatch repair deficiency (dMMR)",
        "subtype": "dMMR + POLE Ultramutated",
        "therapy_prediction": "Anti-PD-1 / Anti-PD-L1 Immunotherapy",
        "clinical_note": "Strong hypermutator biomarker for immune checkpoint blockade.",
    },
    "SBS15": {
        "etiology": "Defective DNA mismatch repair (dMMR / MSI-H)",
        "subtype": "dMMR / MSI-High",
        "therapy_prediction": "Anti-PD-1 / Anti-PD-L1 Immunotherapy (Pembrolizumab/Nivolumab)",
        "clinical_note": "Established biomarker for immune checkpoint inhibitor sensitivity.",
    },
    "SBS18": {
        "etiology": "Damage by reactive oxygen species (ROS)",
        "subtype": "Oxidative DNA Damage",
        "therapy_prediction": "Evaluate Base Excision Repair / PARP-Combination Trials",
        "clinical_note": "Oxidative stress signature; investigate MUTYH/OGG1 status.",
    },
    "SBS20": {
        "etiology": "Concurrent POLD1 mutation and DNA mismatch repair deficiency (dMMR)",
        "subtype": "dMMR + POLD1 Deficient",
        "therapy_prediction": "Anti-PD-1 / Anti-PD-L1 Immunotherapy",
        "clinical_note": "Mismatch repair deficiency biomarker for immunotherapy sensitivity.",
    },
    "SBS21": {
        "etiology": "Defective DNA mismatch repair (dMMR / MSI-H)",
        "subtype": "dMMR / MSI-High",
        "therapy_prediction": "Anti-PD-1 / Anti-PD-L1 Immunotherapy",
        "clinical_note": "Mismatch repair deficiency biomarker for immunotherapy sensitivity.",
    },
    "SBS24": {
        "etiology": "Aflatoxin exposure",
        "subtype": "Mutagen-Induced",
        "therapy_prediction": "",
        "clinical_note": "Environmental mutagen exposure signature.",
    },
    "SBS26": {
        "etiology": "Defective DNA mismatch repair (dMMR / MSI-H)",
        "subtype": "dMMR / MSI-High",
        "therapy_prediction": "Anti-PD-1 / Anti-PD-L1 Immunotherapy",
        "clinical_note": "Mismatch repair deficiency biomarker for immunotherapy sensitivity.",
    },
    "SBS30": {
        "etiology": "Defective base excision repair (NTHL1 deficiency)",
        "subtype": "BER-Deficient (NTHL1)",
        "therapy_prediction": "PARP / DNA-Damage-Response Targeted Agents (investigational)",
        "clinical_note": "Base excision repair defect; evaluate germline/somatic NTHL1 status.",
    },
    "SBS36": {
        "etiology": "Defective base excision repair (MUTYH deficiency)",
        "subtype": "BER-Deficient (MUTYH)",
        "therapy_prediction": "DNA-Damage-Response / Immunotherapy Evaluation",
        "clinical_note": "Oxidative BER repair defect; evaluate germline/somatic MUTYH status.",
    },
    "SBS44": {
        "etiology": "Defective DNA mismatch repair (dMMR / MSI-H)",
        "subtype": "dMMR / MSI-High",
        "therapy_prediction": "Anti-PD-1 / Anti-PD-L1 Immunotherapy",
        "clinical_note": "Mismatch repair deficiency biomarker for immunotherapy sensitivity.",
    },
    "SBS87": {
        "etiology": "Thiopurine chemotherapy treatment",
        "subtype": "Prior-Therapy Imprint",
        "therapy_prediction": "",
        "clinical_note": "Prior therapy-induced mutational imprint.",
    },
}

_LEVEL_RANK = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
_TOKEN_RE = re.compile(r"[A-Z0-9][A-Z0-9\-]{1,}")


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _clean_str(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def load_civic_tables(civic_dir: str | Path = "data/civic") -> dict:
    """Load local CIViC TSV tables and index evidence rows by gene symbol."""
    base = Path(civic_dir)
    ev_path = base / "nightly-AcceptedClinicalEvidenceSummaries.tsv"
    var_path = base / "nightly-VariantSummaries.tsv"
    assert_path = base / "nightly-AcceptedAssertionSummaries.tsv"

    if not ev_path.exists():
        raise FileNotFoundError(f"CIViC clinical evidence file not found: {ev_path}")

    ev_df = pd.read_csv(ev_path, sep="\t", low_memory=False)
    var_df = pd.read_csv(var_path, sep="\t", low_memory=False) if var_path.exists() else pd.DataFrame()
    assert_df = pd.read_csv(assert_path, sep="\t", low_memory=False) if assert_path.exists() else pd.DataFrame()

    known_genes: set[str] = set()
    if not var_df.empty:
        v_gene_col = _pick_col(var_df, ["gene", "feature_name", "entrez_name"])
        if v_gene_col:
            known_genes = {
                _clean_str(g).upper()
                for g in var_df[v_gene_col].dropna().unique()
                if _clean_str(g)
            }

    gene_col = _pick_col(ev_df, ["gene", "feature_name"])
    mp_col = _pick_col(ev_df, ["molecular_profile", "molecular_profile_name"])
    disease_col = _pick_col(ev_df, ["disease"])
    therapy_col = _pick_col(ev_df, ["therapies", "drugs"])
    ev_type_col = _pick_col(ev_df, ["evidence_type"])
    ev_dir_col = _pick_col(ev_df, ["evidence_direction"])
    ev_lvl_col = _pick_col(ev_df, ["evidence_level"])
    sig_col = _pick_col(ev_df, ["significance", "clinical_significance"])
    stmt_col = _pick_col(ev_df, ["evidence_statement", "description"])
    cit_col = _pick_col(ev_df, ["citation"])
    cit_id_col = _pick_col(ev_df, ["citation_id", "pubmed_id"])
    src_type_col = _pick_col(ev_df, ["source_type"])
    eid_col = _pick_col(ev_df, ["evidence_id", "id"])
    url_col = _pick_col(ev_df, ["evidence_civic_url", "molecular_profile_civic_url"])

    gene_index: dict[str, list[dict]] = {}
    for _, row in ev_df.iterrows():
        genes_in_row: set[str] = set()
        if gene_col:
            g = _clean_str(row.get(gene_col)).upper()
            if g:
                genes_in_row.add(g)

        mp_str = _clean_str(row.get(mp_col)) if mp_col else ""
        if not genes_in_row and mp_str:
            tokens = _TOKEN_RE.findall(mp_str.upper())
            if known_genes:
                genes_in_row.update(t for t in tokens if t in known_genes)
            if not genes_in_row and tokens:
                genes_in_row.add(tokens[0])

        if not genes_in_row:
            continue

        eid_raw = _clean_str(row.get(eid_col)) if eid_col else ""
        eid = f"EID{eid_raw}" if eid_raw and not eid_raw.upper().startswith("EID") else eid_raw
        level = _clean_str(row.get(ev_lvl_col)).upper() if ev_lvl_col else ""
        cit_id = _clean_str(row.get(cit_id_col)) if cit_id_col else ""
        src_type = _clean_str(row.get(src_type_col)) if src_type_col else ""
        cit_text = _clean_str(row.get(cit_col)) if cit_col else ""
        citation_label = f"{src_type}:{cit_id}" if src_type and cit_id else (cit_id or cit_text)

        record = {
            "evidence_id": eid,
            "molecular_profile": mp_str,
            "disease": _clean_str(row.get(disease_col)) if disease_col else "",
            "therapies": _clean_str(row.get(therapy_col)) if therapy_col else "",
            "evidence_type": _clean_str(row.get(ev_type_col)) if ev_type_col else "",
            "evidence_direction": _clean_str(row.get(ev_dir_col)) if ev_dir_col else "",
            "evidence_level": level,
            "significance": _clean_str(row.get(sig_col)) if sig_col else "",
            "citation": citation_label,
            "citation_detail": cit_text,
            "url": _clean_str(row.get(url_col)) if url_col else "",
            "statement": _clean_str(row.get(stmt_col))[:240] if stmt_col else "",
        }
        for g in genes_in_row:
            gene_index.setdefault(g, []).append(record)

    for g, recs in gene_index.items():
        recs.sort(
            key=lambda r: (
                0 if r["evidence_type"].lower() == "predictive" else 1,
                0 if r["therapies"] else 1,
                0 if r["evidence_direction"].lower() == "supports" else 1,
                _LEVEL_RANK.get(r["evidence_level"], 9),
            )
        )

    return {
        "gene_index": gene_index,
        "total_evidence_items": int(len(ev_df)),
        "total_assertions": int(len(assert_df)),
        "indexed_genes": len(gene_index),
        "sources": [p.name for p in (ev_path, var_path, assert_path) if p.exists()],
    }


# --------------------------------------------------------------------------- #
# Naive Top-10 Canonical Hotspot Baseline
#
# The comparator the pipeline is measured against: would a clinician scanning
# only the ten most-mutated canonical oncogenes/tumour suppressors have found
# anything actionable in this patient?
#
# Defined here, not in eval/run_eval.py, so the dashboard card and the cohort
# benchmark can never quote different gene lists.
# --------------------------------------------------------------------------- #
TOP10_CANONICAL_GENES = {
    "TP53", "KRAS", "PIK3CA", "BRAF", "EGFR",
    "CTNNB1", "APC", "PTEN", "NRAS", "IDH1",
}


def baseline_top10_comparison(mutations, evidence_result: dict | None = None) -> dict:
    """
    Per-patient head-to-head against the naive top-10 hotspot baseline.

    ``baseline_hit`` mirrors eval/run_eval.py exactly: the baseline "finds"
    something only if one of the ten canonical genes is mutated. The pipeline
    counts a finding from any of its three routes (direct CIViC gene,
    unmutated STRING hub, or COSMIC signature rule).
    """
    genes = set()
    if mutations is not None and not getattr(mutations, "empty", True) \
            and "gene" in mutations.columns:
        genes = {
            str(g).upper() for g in mutations["gene"].dropna().unique()
            if str(g).upper() not in ("", "UNKNOWN", "NAN")
        }

    matched = sorted(genes & TOP10_CANONICAL_GENES)
    ev = evidence_result or {}
    direct = list(ev.get("actionable_mutated_genes") or [])
    hubs = list(ev.get("actionable_hub_genes") or [])
    sigs = list(ev.get("actionable_signatures") or [])
    total = len(direct) + len(hubs) + len(sigs)

    baseline_hit = len(matched) > 0
    pipeline_hit = total > 0

    if pipeline_hit and not baseline_hit:
        verdict = "BASELINE_BLIND"      # the case the project exists to catch
    elif pipeline_hit and baseline_hit:
        verdict = "BOTH_ACTIONABLE"
    elif baseline_hit:
        verdict = "BASELINE_ONLY"
    else:
        verdict = "NO_SIGNAL"

    return {
        "baseline_hit": baseline_hit,
        "baseline_genes_matched": matched,
        "baseline_gene_count": len(matched),
        "baseline_panel_size": len(TOP10_CANONICAL_GENES),
        "pipeline_hit": pipeline_hit,
        "pipeline_finding_count": total,
        "pipeline_direct_genes": len(direct),
        "pipeline_hub_genes": len(hubs),
        "pipeline_signature_rules": len(sigs),
        "verdict": verdict,
    }


# --------------------------------------------------------------------------- #
# Resistance Conflict Guard
#
# A sensitivity recommendation is only as good as the resistance evidence sitting
# beside it. This cross-checks every sensitivity row in the unified tumour board
# table against the patient's FULL resistance_alerts list (not the truncated
# slice that reaches the table) and grades the conflict by where the resistance
# variant sits in the clonal hierarchy: resistance in the trunk is a different
# clinical proposition from resistance in a minor subclone.
# --------------------------------------------------------------------------- #
_THERAPY_SPLIT = (",", ";", " and ", " + ", " plus ")


def _therapy_tokens(value) -> set:
    """Normalised therapy names. Combination strings become their components."""
    text = _clean_str(value).lower()
    if not text:
        return set()
    parts = [text]
    for sep in _THERAPY_SPLIT:
        parts = [piece for chunk in parts for piece in chunk.split(sep)]
    return {p.strip(" .()") for p in parts if len(p.strip(" .()")) > 2}


def _build_gene_clone_map(mutations, clones_result: dict | None) -> dict:
    """
    gene -> the clone dict it most likely belongs to.

    Representative genes give an exact assignment straight from core/clones.py.
    Everything else is placed by its observed VAF falling inside a clone's
    [vaf_min, vaf_max] band, which is how those clusters were defined. Genes with
    no usable VAF are left unassigned rather than guessed at.
    """
    clones = (clones_result or {}).get("clones") or []
    if not clones:
        return {}

    mapping: dict[str, dict] = {}
    for clone in clones:
        for gene in clone.get("representative_genes", []) or []:
            mapping.setdefault(str(gene).upper(), clone)

    if mutations is None or getattr(mutations, "empty", True):
        return mapping
    if "gene" not in mutations.columns or "vaf" not in mutations.columns:
        return mapping

    sub = mutations[["gene", "vaf"]].dropna()
    if sub.empty:
        return mapping
    # Highest VAF per gene: the most clonal observation of that gene.
    peak = sub.assign(gene=sub["gene"].astype(str).str.upper()).groupby("gene")["vaf"].max()
    for gene, vaf in peak.items():
        if gene in mapping:
            continue
        try:
            v = float(vaf)
        except (TypeError, ValueError):
            continue
        inside = [c for c in clones
                  if float(c.get("vaf_min", 0.0)) <= v <= float(c.get("vaf_max", 0.0))]
        pool = inside or clones
        mapping[gene] = min(pool, key=lambda c: abs(float(c.get("mean_vaf", 0.0)) - v))
    return mapping


def annotate_safety_flags(
    oncology_table: list[dict],
    resistance_alerts: list[dict],
    mutations=None,
    clones_result: dict | None = None,
) -> list[dict]:
    """
    Add ``safety_flag`` and ``safety_reason`` to every tumour board row and
    return the list of conflicts found.

    Flags:
      CLEAR                        - no resistance evidence against this therapy
      CAUTION_SUBCLONAL_RESISTANCE - resistance variant sits in a non-trunk clone
      CONFLICT_RESISTANCE          - resistance variant is trunk/clonal, or its
                                     clone could not be determined
    """
    gene_clone = _build_gene_clone_map(mutations, clones_result)
    clones = (clones_result or {}).get("clones") or []
    # The trunk is rank 0 as emitted by core/clones.py; its id and label are read
    # from that result and never assumed to be "C1".
    trunk_id = str(clones[0].get("clone_id")) if clones else None

    resistance_index = []
    for alert in resistance_alerts or []:
        gene = str(alert.get("gene", "")).upper()
        resistance_index.append({
            "gene": gene,
            "tokens": _therapy_tokens(alert.get("therapies")),
            "evidence_id": alert.get("evidence_id"),
            "molecular_profile": alert.get("molecular_profile"),
            "clone": gene_clone.get(gene),
        })

    def _is_subclonal(entry) -> bool:
        clone = entry["clone"]
        return bool(clone) and str(clone.get("clone_id")) != trunk_id

    conflicts = []
    for row in oncology_table or []:
        if str(row.get("call", "")).upper().startswith("RESISTANCE"):
            row["safety_flag"] = "CONFLICT_RESISTANCE"
            row["safety_reason"] = "This row is itself a resistance finding."
            continue

        row_tokens = _therapy_tokens(row.get("predicted_therapy"))
        matches = [r for r in resistance_index if row_tokens & r["tokens"]]
        if not matches:
            row["safety_flag"] = "CLEAR"
            row["safety_reason"] = (
                "No CIViC resistance evidence matched this therapy for this patient."
            )
            continue

        # Trunk-level resistance outranks subclonal: report the worst case.
        worst = next((m for m in matches if not _is_subclonal(m)), matches[0])
        clone = worst["clone"]
        if _is_subclonal(worst):
            row["safety_flag"] = "CAUTION_SUBCLONAL_RESISTANCE"
            row["safety_reason"] = (
                f"{worst['gene']} resistance evidence ({worst['evidence_id']}) against this "
                f"therapy; variant sits in {clone.get('clone_id')} - {clone.get('role')} "
                f"(mean VAF {clone.get('mean_vaf')}), a subclonal population."
            )
        else:
            where = (
                f"{clone.get('clone_id')} - {clone.get('role')}"
                if clone else "a clone that could not be determined from VAF"
            )
            row["safety_flag"] = "CONFLICT_RESISTANCE"
            row["safety_reason"] = (
                f"{worst['gene']} resistance evidence ({worst['evidence_id']}) directly opposes "
                f"this therapy; variant assigned to {where}."
            )

        conflicts.append({
            "biomarker": row.get("biomarker"),
            "therapy": row.get("predicted_therapy"),
            "safety_flag": row["safety_flag"],
            "safety_reason": row["safety_reason"],
            "resistance_gene": worst["gene"],
            "resistance_evidence_id": worst["evidence_id"],
            "resistance_molecular_profile": worst["molecular_profile"],
            "clone_id": (clone or {}).get("clone_id"),
            "clone_role": (clone or {}).get("role"),
        })

    return conflicts


def lookup_evidence(
    mutations: pd.DataFrame,
    civic_db: dict | None = None,
    pathways_result: dict | None = None,
    signatures_result: dict | None = None,
    clones_result: dict | None = None,
    max_per_gene: int = 3,
    top_k: int = 15,
) -> dict:
    """
    Ground mutated genes, unmutated PPI hub targets, and COSMIC signatures
    against local CIViC clinical evidence and COSMIC v3.4 therapy rules.
    """
    if civic_db is None:
        civic_db = load_civic_tables()

    gene_index: dict[str, list[dict]] = civic_db["gene_index"]

    mutated_genes = sorted(
        {
            str(g).upper()
            for g in mutations["gene"].dropna().unique()
            if str(g).upper() not in ("", "UNKNOWN", "NAN")
        }
    )

    gene_to_clone: dict[str, str] = {}
    if clones_result and clones_result.get("clones"):
        for c in clones_result["clones"]:
            label = f"{c['clone_id']} ({c['role']}, VAF {c['mean_vaf']:.2f})"
            for g in c.get("representative_genes", []):
                gene_to_clone.setdefault(str(g).upper(), label)

    gene_to_pathway: dict[str, str] = {}
    if pathways_result and pathways_result.get("top_direct_pathways"):
        for p in pathways_result["top_direct_pathways"]:
            for g in p.get("genes", []):
                gene_to_pathway.setdefault(str(g).upper(), p["pathway_name"])

    hub_genes = []
    if pathways_result and pathways_result.get("network_hub_targets"):
        hub_genes = [
            str(h["gene"]).upper()
            for h in pathways_result["network_hub_targets"]
            if str(h["gene"]).upper() not in mutated_genes
        ]

    def _collect(genes: list[str], target_origin: str, exclude_wildtype: bool) -> list[dict]:
        hits = []
        for g in genes:
            recs = gene_index.get(g, [])
            if exclude_wildtype:
                recs = [r for r in recs if "wildtype" not in r["molecular_profile"].lower()]
            if not recs:
                continue
            for r in recs[:max_per_gene]:
                item = dict(r)
                item["gene"] = g
                item["target_origin"] = target_origin
                item["clone_context"] = gene_to_clone.get(g, "Detected / Network")
                item["pathway_context"] = gene_to_pathway.get(g, "PPI Convergence / Signaling")
                hits.append(item)
        hits.sort(
            key=lambda r: (
                0 if r["evidence_type"].lower() == "predictive" else 1,
                0 if r["therapies"] else 1,
                _LEVEL_RANK.get(r["evidence_level"], 9),
                r["gene"],
            )
        )
        return hits

    direct_hits = _collect(mutated_genes, "Direct Mutated Gene", exclude_wildtype=True)
    hub_hits = _collect(hub_genes, "PPI Convergence Hub (Unmutated)", exclude_wildtype=False)

    sensitivity_therapies = [
        h for h in direct_hits + hub_hits
        if h["therapies"]
        and "sensitivity" in h["significance"].lower()
        and h["evidence_direction"].lower() == "supports"
    ][:top_k]

    resistance_alerts = [
        h for h in direct_hits + hub_hits
        if h["therapies"]
        and "resistance" in h["significance"].lower()
        and h["evidence_direction"].lower() == "supports"
    ][:top_k]

    # Ground COSMIC signatures -> actionable subtype & drug sensitivity predictions
    signature_notes = []
    actionable_signatures = []
    if signatures_result and signatures_result.get("top_signatures"):
        for s in signatures_result["top_signatures"]:
            sig_name = s["signature"]
            info = COSMIC_ETIOLOGY.get(
                sig_name,
                {
                    "etiology": "COSMIC v3.4 SBS catalog (uncharacterized or rare etiology)",
                    "subtype": "Unclassified Signature",
                    "therapy_prediction": "",
                    "clinical_note": "No direct single-signature therapy rule in local map.",
                },
            )
            entry = {
                "signature": sig_name,
                "contribution_pct": s["contribution_pct"],
                "etiology": info["etiology"],
                "subtype": info["subtype"],
                "therapy_prediction": info["therapy_prediction"],
                "clinical_note": info["clinical_note"],
                "source": signatures_result.get("source", "COSMIC_v3.4_SBS_GRCh38.txt"),
            }
            signature_notes.append(entry)
            if info["therapy_prediction"] and s["contribution_pct"] >= 10.0:
                actionable_signatures.append(entry)

    # Build unified Oncology Molecular Tumor Board Table
    oncology_table = []
    for s in actionable_signatures[:4]:
        oncology_table.append(
            {
                "biomarker": f"{s['signature']} ({s['contribution_pct']}%)",
                "origin": "COSMIC DNA-Repair / Mutational Signature",
                "clone_context": "Genome-Wide Process",
                "pathway_or_etiology": s["subtype"] + " — " + s["etiology"],
                "predicted_therapy": s["therapy_prediction"],
                "call": "Signature Sensitivity",
                "evidence_ref": f"COSMIC v3.4 ({s['source']})",
            }
        )
    for h in sensitivity_therapies[:6]:
        oncology_table.append(
            {
                "biomarker": f"{h['gene']} ({h['molecular_profile']})",
                "origin": h["target_origin"],
                "clone_context": h["clone_context"],
                "pathway_or_etiology": h["pathway_context"],
                "predicted_therapy": h["therapies"],
                "call": h["significance"],
                "evidence_ref": f"{h['evidence_id']} | Lvl {h['evidence_level']} | {h['citation']}",
            }
        )
    for h in resistance_alerts[:4]:
        oncology_table.append(
            {
                "biomarker": f"{h['gene']} ({h['molecular_profile']})",
                "origin": h["target_origin"],
                "clone_context": h["clone_context"],
                "pathway_or_etiology": h["pathway_context"],
                "predicted_therapy": h["therapies"],
                "call": f"RESISTANCE: {h['significance']}",
                "evidence_ref": f"{h['evidence_id']} | Lvl {h['evidence_level']} | {h['citation']}",
            }
        )

    # Cross-check every sensitivity row against the FULL resistance list, not the
    # truncated slice that reaches the table, and grade each conflict by clonal position.
    resistance_conflicts = annotate_safety_flags(
        oncology_table, resistance_alerts, mutations=mutations, clones_result=clones_result
    )

    return {
        "resistance_conflicts": resistance_conflicts,
        "actionable_mutated_genes": sorted({h["gene"] for h in direct_hits}),
        "actionable_hub_genes": sorted({h["gene"] for h in hub_hits}),
        "actionable_signatures": actionable_signatures,
        "direct_evidence": direct_hits[:top_k],
        "hub_evidence": hub_hits[:top_k],
        "sensitivity_therapies": sensitivity_therapies,
        "resistance_alerts": resistance_alerts,
        "signature_interpretations": signature_notes,
        "oncology_table": oncology_table,
        "sources": civic_db["sources"],
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.parser import parse_mutations
    from core.signatures import decompose_signatures
    from core.clones import estimate_clones

    civic = load_civic_tables()
    muts = parse_mutations("data/cohort/data_mutations.txt")
    sid = muts[muts["gene"].isin(["TP53", "CTNNB1"])]["sample_id"].value_counts().index[0]
    sub = muts[muts["sample_id"] == sid]

    ev_res = lookup_evidence(
        sub,
        civic_db=civic,
        signatures_result=decompose_signatures(sub),
        clones_result=estimate_clones(sub),
    )
    print(f"Sample {sid}: {len(ev_res['oncology_table'])} unified Oncology Table rows")
    for row in ev_res["oncology_table"][:5]:
        print(f"  {row['biomarker']} | {row['call']} -> {row['predicted_therapy']}")
