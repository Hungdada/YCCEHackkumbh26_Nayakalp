from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def _label_clone(rank: int, mean_vaf: float, total_clones: int) -> str:
    """Assign a biological clone role based on VAF rank and allele frequency."""
    if rank == 0:
        return "Trunk (Clonal)"
    if mean_vaf < 0.15:
        return "Minor Subclone (Resistance Risk)"
    if rank == total_clones - 1 and total_clones >= 3:
        return "Late Branch Subclone"
    return "Branch Subclone"


def estimate_clones(
    mutations: pd.DataFrame,
    max_clones: int = 4,
    random_state: int = 42,
) -> dict:
    """
    Cluster tumor mutations by VAF into clonal (trunk) vs. subclonal (branch)
    populations using BIC-selected Gaussian Mixture Models.
    Preserves low-VAF variants to detect minor resistant subclones.
    """
    valid = mutations.dropna(subset=["vaf"]).copy()
    valid = valid[(valid["vaf"] > 0.0) & (valid["vaf"] <= 1.0)].reset_index(drop=True)

    if len(valid) == 0:
        return {
            "total_vaf_mutations": 0,
            "estimated_purity": 0.0,
            "num_clones": 0,
            "shannon_diversity": 0.0,
            "low_vaf_mutation_count": 0,
            "clones": [],
            "warning": "No valid VAF values available for clonal clustering.",
        }

    vafs = valid["vaf"].values.reshape(-1, 1)
    n_unique = int(np.unique(np.round(vafs, 4)).size)
    max_k = min(max_clones, n_unique, max(1, len(valid) // 5))
    max_k = max(1, max_k)

    best_gmm = None
    best_bic = np.inf
    for k in range(1, max_k + 1):
        gmm = GaussianMixture(
            n_components=k,
            random_state=random_state,
            n_init=5,
            reg_covar=1e-4,
        )
        gmm.fit(vafs)
        bic = gmm.bic(vafs)
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm

    labels = best_gmm.predict(vafs)
    valid["raw_cluster"] = labels

    # Estimate tumor purity from the 90th percentile VAF (diploid heterozygous approx.)
    est_purity = float(min(1.0, max(0.1, 2.0 * np.percentile(vafs, 90))))

    # Rank clusters by descending mean VAF (cluster 0 = Trunk)
    cluster_means = valid.groupby("raw_cluster")["vaf"].mean().sort_values(ascending=False)
    ordered_ids = list(cluster_means.index)
    n_clones = len(ordered_ids)

    clones = []
    proportions = []
    for rank, cid in enumerate(ordered_ids):
        sub = valid[valid["raw_cluster"] == cid]
        mean_vaf = float(sub["vaf"].mean())
        est_ccf = float(min(1.0, (2.0 * mean_vaf) / est_purity))
        prop = len(sub) / len(valid)
        proportions.append(prop)

        genes = [
            str(g)
            for g in sub["gene"].value_counts().index
            if str(g).upper() not in ("", "UNKNOWN", "NAN")
        ]

        clones.append(
            {
                "clone_id": f"C{rank + 1}",
                "role": _label_clone(rank, mean_vaf, n_clones),
                "mean_vaf": round(mean_vaf, 4),
                "vaf_min": round(float(sub["vaf"].min()), 4),
                "vaf_max": round(float(sub["vaf"].max()), 4),
                "estimated_ccf": round(est_ccf, 3),
                "mutation_count": int(len(sub)),
                "mutation_share_pct": round(prop * 100.0, 2),
                "representative_genes": genes[:10],
            }
        )

    # Shannon diversity index of clonal mutation shares
    p_arr = np.array([p for p in proportions if p > 0])
    shannon = float(-np.sum(p_arr * np.log(p_arr)))
    low_vaf_count = int((valid["vaf"] < 0.15).sum())

    return {
        "total_vaf_mutations": int(len(valid)),
        "estimated_purity": round(est_purity, 3),
        "num_clones": n_clones,
        "shannon_diversity": round(shannon, 4),
        "low_vaf_mutation_count": low_vaf_count,
        "clones": clones,
    }


def simulate_therapy(
    clones_result: dict,
    steps: int = 60,
    cycle_length: int = 5,
    relapse_threshold: float = 0.60,
) -> dict:
    """
    Simulate tumor clonal dynamics under a competitive Lotka-Volterra model:
      - Monotherapy: continuous Drug A (targets Trunk; minor subclones resist -> competitive release)
      - Rotation: alternates Drug A (Trunk-targeted) and Drug B (Subclone/Hub-targeted)
    """
    clones = clones_result.get("clones", [])
    if not clones:
        return {"error": "No clones available for simulation."}

    # Initialize starting tumor burden at 50% of carrying capacity (K = 1.0)
    initial_total = 0.50
    names = [f"{c['clone_id']} ({c['role']})" for c in clones]
    raw_weights = np.array([max(c["estimated_ccf"] * c["mutation_share_pct"], 1.0) for c in clones], dtype=float)
    init_pops = initial_total * (raw_weights / raw_weights.sum())

    latent_seeded = False
    if len(init_pops) == 1:
        # Seed a 2% latent resistant subpopulation so evolutionary dynamics can be evaluated
        init_pops = np.array([initial_total * 0.98, initial_total * 0.02])
        names.append("C2 (Latent Resistant Risk)")
        latent_seeded = True

    n = len(init_pops)
    # Growth rates (trunk slightly faster; resistant branches carry mild fitness cost)
    growth_rates = np.array([0.14] + [0.11] * (n - 1))
    # Drug A (Trunk-targeted): strong on trunk, weak on resistant branches
    kill_drug_a = np.array([0.24] + [0.015] * (n - 1))
    # Drug B (Branch / pathway-hub targeted): moderate on trunk, strong on resistant branches
    kill_drug_b = np.array([0.08] + [0.22] * (n - 1))

    def _run(mode: str) -> dict:
        pops = init_pops.copy()
        history = {name: [round(float(pops[i]), 4)] for i, name in enumerate(names)}
        total_burden = [round(float(pops.sum()), 4)]
        active_drug = ["Start"]
        min_burden = float(pops.sum())
        relapse_step = None

        for t in range(1, steps + 1):
            if mode == "monotherapy":
                d = kill_drug_a
                drug_label = "Drug A"
            else:
                # Alternate Drug A and Drug B every `cycle_length` steps
                use_a = ((t - 1) // cycle_length) % 2 == 0
                d = kill_drug_a if use_a else kill_drug_b
                drug_label = "Drug A" if use_a else "Drug B"

            total = float(pops.sum())
            delta = pops * (growth_rates * max(0.0, 1.0 - total) - d)
            pops = np.clip(pops + delta, 0.0, 1.0)

            new_total = float(pops.sum())
            min_burden = min(min_burden, new_total)
            if relapse_step is None and new_total >= relapse_threshold and new_total > min_burden + 0.05:
                relapse_step = t

            for i, name in enumerate(names):
                history[name].append(round(float(pops[i]), 4))
            total_burden.append(round(new_total, 4))
            active_drug.append(drug_label)

        return {
            "time_steps": list(range(steps + 1)),
            "total_burden": total_burden,
            "clone_trajectories": history,
            "active_drug": active_drug,
            "min_burden": round(min_burden, 4),
            "final_burden": total_burden[-1],
            "relapse_step": relapse_step,
        }

    mono = _run("monotherapy")
    rot = _run("rotation")

    mono_t = mono["relapse_step"] if mono["relapse_step"] is not None else steps
    rot_t = rot["relapse_step"] if rot["relapse_step"] is not None else steps

    return {
        "latent_resistant_seeded": latent_seeded,
        "relapse_threshold": relapse_threshold,
        "monotherapy": mono,
        "rotation": rot,
        "summary": {
            "monotherapy_final_burden": mono["final_burden"],
            "rotation_final_burden": rot["final_burden"],
            "monotherapy_relapse_step": mono["relapse_step"],
            "rotation_relapse_step": rot["relapse_step"],
            "burden_reduction_pct": round(
                ((mono["final_burden"] - rot["final_burden"]) / max(mono["final_burden"], 1e-6)) * 100.0,
                1,
            ),
            "relapse_delay_steps": rot_t - mono_t,
        },
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.parser import parse_mutations

    muts = parse_mutations("data/cohort/data_mutations.txt")
    # Pick a sample with enough mutations to show clear clonal structure
    counts = muts["sample_id"].value_counts()
    sample_id = counts[counts >= 60].index[-1]
    sample_muts = muts[muts["sample_id"] == sample_id]

    clone_res = estimate_clones(sample_muts)
    print(f"=== Clonal Architecture: {sample_id} ===")
    print(
        f"Mutations with VAF: {clone_res['total_vaf_mutations']} | "
        f"Est. Purity: {clone_res['estimated_purity']} | "
        f"Clones: {clone_res['num_clones']} | "
        f"Shannon Diversity: {clone_res['shannon_diversity']} | "
        f"Low-VAF (<0.15): {clone_res['low_vaf_mutation_count']}"
    )
    for c in clone_res["clones"]:
        genes = ", ".join(c["representative_genes"][:5])
        print(
            f"  {c['clone_id']} | {c['role']:<32} | mean VAF={c['mean_vaf']:.3f} "
            f"(CCF={c['estimated_ccf']:.2f}) | n={c['mutation_count']:<3} ({c['mutation_share_pct']:>5.1f}%) | {genes}"
        )

    sim = simulate_therapy(clone_res)
    s = sim["summary"]
    print("\n=== Therapy Simulation (60 steps) ===")
    print(f"  Monotherapy -> final burden: {s['monotherapy_final_burden']} | relapse step: {s['monotherapy_relapse_step']}")
    print(f"  Rotation    -> final burden: {s['rotation_final_burden']} | relapse step: {s['rotation_relapse_step']}")
    print(f"  Burden reduction with rotation: {s['burden_reduction_pct']}% (relapse delay: +{s['relapse_delay_steps']} steps)")
