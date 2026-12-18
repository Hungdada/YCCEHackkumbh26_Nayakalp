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


# ---------------------------------------------------------------------------
# Presentation payloads
#
# Built only from estimate_clones() and simulate_therapy() outputs plus the
# optional lookup_evidence() result, so they work on any unseen .maf. Clone
# identity follows the same convention as core.fishplot._sim_to_pyfish_tables:
# PyFish Id `i` is clone_trajectories key `i`, trunk is Id 0, and the parent
# table uses ['ParentId', 'ChildId']. fishplot is deliberately not imported --
# that would pull the pyfish dependency into clone estimation.
# ---------------------------------------------------------------------------


def _default_parent_tree(n_clones: int) -> pd.DataFrame:
    """Trunk-rooted parent table, matching core.fishplot._sim_to_pyfish_tables."""
    return pd.DataFrame(
        [[0, cid] for cid in range(1, n_clones)], columns=["ParentId", "ChildId"]
    )


def _depths_from_parent_tree(n_clones: int, parent_tree_df: pd.DataFrame) -> tuple[dict, dict]:
    """Horizontal depth per clone: trunk 0, its children 1, their children 2...

    Depth is walked from the parent link rather than assumed, so a nested tree
    renders correctly if parent_tree_df ever stops being trunk-rooted.
    """
    parent_of: dict[int, int] = {}
    for row in parent_tree_df.itertuples(index=False):
        parent_of[int(row.ChildId)] = int(row.ParentId)

    depths: dict[int, int] = {}
    for cid in range(n_clones):
        seen, node, chain = set(), cid, []
        while node in parent_of and node not in seen:
            seen.add(node)
            chain.append(node)
            node = parent_of[node]
        depths[cid] = len(chain)          # node itself is a root when chain is empty
    return depths, parent_of


def _rotation_windows(active_drug: list[str], time_steps: list[int]) -> tuple[list, int | None]:
    """Contiguous drug windows and the first switch, read from the simulation."""
    windows: list[dict] = []
    first_switch: int | None = None
    for idx, drug in enumerate(active_drug):
        if drug == "Start":
            continue
        step = int(time_steps[idx]) if idx < len(time_steps) else idx
        if windows and windows[-1]["drug"] == drug:
            windows[-1]["end_step"] = step
            windows[-1]["length"] = windows[-1]["end_step"] - windows[-1]["start_step"] + 1
        else:
            if windows and first_switch is None:
                first_switch = step
            windows.append({"drug": drug, "start_step": step, "end_step": step, "length": 1})
    return windows, first_switch


def build_clone_tree_payload(
    clones_result: dict,
    sim_result: dict,
    evidence_result: dict | None = None,
    parent_tree_df: pd.DataFrame | None = None,
    high_share_threshold: float = 0.50,
) -> tuple[dict, dict]:
    """Return ``(tree_payload, rotation_kpis)``, both JSON-serializable.

    Nothing here is hardcoded to a cohort: clone count, names, genes, depths
    and drug windows are all read from the clustering and Lotka-Volterra
    outputs, so an unseen uploaded .maf renders the same way.

    A ``RELAPSE RISK`` label means monotherapy lets that lineage expand or end
    dominant in this simulation. It is a model projection under the stated
    growth and kill parameters, not a clinical prediction.

    Note on roles: a branch is ``Resistant Branch`` when it expands under
    continuous monotherapy, which is what competitive release means here.
    With simulate_therapy's current parameters (branch kill 0.015 against
    growth 0.11) a branch can only shrink once total burden exceeds ~0.86,
    and monotherapy drives burden down, so every branch expands and
    ``Sensitive Branch`` is not reachable. The label is kept because it
    becomes reachable as soon as branch kill is raised; it is not dead code
    dressed up as an outcome.
    """
    empty_tree = {
        "nodes": [], "edges": [], "columns": [], "max_depth": 0,
        "interpretation": "No clonal structure available for this sample.",
    }
    empty_kpis = {
        "burden_reduction_pct": None, "monotherapy_final_burden": None,
        "rotation_final_burden": None, "lowest_vaf_resistant_branch": None,
        "rotation_schedule": {"windows": [], "switch_step": None, "cycle_length": None},
        "available": False,
    }
    if not clones_result or not clones_result.get("clones"):
        return empty_tree, empty_kpis
    if not sim_result or "monotherapy" not in sim_result or "rotation" not in sim_result:
        return empty_tree, empty_kpis

    mono = sim_result["monotherapy"]
    rot = sim_result["rotation"]
    names = list(mono["clone_trajectories"].keys())
    n = len(names)
    if n == 0:
        return empty_tree, empty_kpis

    if parent_tree_df is None:
        parent_tree_df = _default_parent_tree(n)
    depths, parent_of = _depths_from_parent_tree(n, parent_tree_df)

    clone_defs = clones_result.get("clones", [])
    # Normalise against the sum of the per-clone rows actually displayed, not
    # total_burden[-1]: that total is rounded to 4 dp independently of the clone
    # rows, so when the final burden is small (rotation often ends near 0.05) the
    # rounding is ~0.2% in relative terms and the displayed shares stop summing
    # to 100%. Summing the same rows keeps the tree, the KPI card and the
    # trajectory table in exact agreement.
    mono_final_total = max(
        sum(float(mono["clone_trajectories"][n][-1]) for n in names), 1e-9)
    rot_final_total = max(
        sum(float(rot["clone_trajectories"].get(n, mono["clone_trajectories"][n])[-1])
            for n in names), 1e-9)

    # gene -> first matching CIViC resistance alert, for grounded node notes
    alert_by_gene: dict[str, dict] = {}
    for alert in (evidence_result or {}).get("resistance_alerts", []) or []:
        alert_by_gene.setdefault(str(alert.get("gene", "")).upper(), alert)

    nodes, per_depth = [], {}
    for idx, name in enumerate(names):
        clone = clone_defs[idx] if idx < len(clone_defs) else None
        traj = mono["clone_trajectories"][name]
        rot_traj = rot["clone_trajectories"].get(name, traj)
        initial_pop = float(traj[0])
        mono_final_pop = float(traj[-1])
        rot_final_pop = float(rot_traj[-1])
        mono_share = mono_final_pop / mono_final_total
        rot_share = rot_final_pop / rot_final_total
        expands = mono_final_pop > initial_pop + 1e-9
        depth = depths[idx]

        existing_role = str(clone["role"]) if clone else ""
        resistant_by_label = any(
            token in (existing_role + " " + name).lower()
            for token in ("resist", "latent", "minor subclone")
        )
        if depth == 0:
            role = "Trunk"
        elif expands or resistant_by_label or mono_share >= high_share_threshold:
            role = "Resistant Branch"
        else:
            role = "Sensitive Branch"

        genes = list(clone.get("representative_genes", [])) if clone else []
        note, note_source = "", ""
        for g in genes:
            hit = alert_by_gene.get(str(g).upper())
            if hit:
                therapy = hit.get("therapies", "") or "therapy unspecified"
                note = (f"CIViC resistance evidence: {hit.get('gene', g)} "
                        f"({hit.get('molecular_profile', '')}) — {therapy}")
                note_source = (f"{hit.get('evidence_id', '')} | Lvl "
                               f"{hit.get('evidence_level', '')} | {hit.get('citation', '')}").strip(" |")
                break

        nodes.append({
            "id": int(idx),
            "clone_id": str(clone["clone_id"]) if clone else f"C{idx + 1}",
            "name": str(name),
            "role": role,
            "depth": int(depth),
            "parent_id": int(parent_of[idx]) if idx in parent_of else None,
            "vaf": float(clone["mean_vaf"]) if clone else None,
            "ccf": float(clone["estimated_ccf"]) if clone else None,
            "mutation_count": int(clone["mutation_count"]) if clone else None,
            "mutated_genes": genes,
            "monotherapy_final_share_pct": round(mono_share * 100.0, 2),
            "rotation_final_share_pct": round(rot_share * 100.0, 2),
            "expands_under_monotherapy": bool(expands),
            "evidence_note": note,
            "evidence_ref": note_source,
            "kind": "clone",
        })
        per_depth.setdefault(depth, []).append(idx)

    edges = [{"source": int(p), "target": int(c), "kind": "lineage"}
             for c, p in parent_of.items() if 0 <= p < n and 0 <= c < n]

    # Right-hand forecast column, linked from each branch (trunk if none exist)
    max_clone_depth = max(depths.values()) if depths else 0
    forecast_depth = max_clone_depth + 1
    branch_ids = [nd["id"] for nd in nodes if nd["depth"] > 0]
    source_ids = branch_ids or [nd["id"] for nd in nodes if nd["depth"] == 0]
    by_id = {nd["id"]: nd for nd in nodes}
    for src in source_ids:
        nd = by_id[src]
        risk = nd["expands_under_monotherapy"] or (
            nd["monotherapy_final_share_pct"] >= high_share_threshold * 100.0)
        fid = f"forecast_{src}"
        nodes.append({
            "id": fid,
            "clone_id": nd["clone_id"],
            "name": f"{nd['clone_id']} outcome",
            "role": "Forecast",
            "depth": int(forecast_depth),
            "parent_id": int(src),
            "outcome": "RELAPSE RISK" if risk else "SUPPRESSED",
            "monotherapy_final_share_pct": nd["monotherapy_final_share_pct"],
            "rotation_final_share_pct": nd["rotation_final_share_pct"],
            "basis": ("expands under continuous monotherapy"
                      if nd["expands_under_monotherapy"]
                      else ("dominant at the final step" if risk else
                            "contained under both schedules")),
            "kind": "forecast",
        })
        edges.append({"source": int(src), "target": fid, "kind": "forecast"})
        per_depth.setdefault(forecast_depth, []).append(fid)

    # Evenly centre each column vertically so nodes never overlap
    index_by_key = {nd["id"]: i for i, nd in enumerate(nodes)}
    columns = []
    for depth in sorted(per_depth):
        members = per_depth[depth]
        total = len(members)
        for slot, key in enumerate(members):
            nodes[index_by_key[key]]["x"] = int(depth)
            nodes[index_by_key[key]]["y"] = round((slot + 0.5) / total, 4)
            nodes[index_by_key[key]]["column_slot"] = int(slot)
            nodes[index_by_key[key]]["column_size"] = int(total)
        columns.append({
            "depth": int(depth),
            "label": ("Trunk" if depth == 0 else
                      ("Forecast" if depth == forecast_depth else f"Branch depth {depth}")),
            "node_count": int(total),
        })

    tree_payload = {
        "nodes": nodes,
        "edges": edges,
        "columns": columns,
        "max_depth": int(forecast_depth),
        "interpretation": (
            "Projected clone dynamics under the simulated growth and kill "
            "parameters. RELAPSE RISK marks a lineage that expands or ends "
            "dominant under continuous monotherapy; it is a model projection, "
            "not a clinical prediction."
        ),
    }

    # --- rotation KPIs -----------------------------------------------------
    summary = sim_result.get("summary", {})
    resistant_nodes = [nd for nd in nodes
                       if nd["kind"] == "clone" and nd["role"] == "Resistant Branch"
                       and nd.get("vaf") is not None]
    lowest = min(resistant_nodes, key=lambda nd: nd["vaf"]) if resistant_nodes else None
    if lowest is None:
        # A single-clone sample has a latent resistant population seeded by
        # simulate_therapy rather than observed, so it carries no baseline VAF.
        # Report it as such instead of dropping the KPI entirely.
        latent = next((nd for nd in nodes if nd["kind"] == "clone"
                       and nd["role"] == "Resistant Branch" and nd.get("vaf") is None), None)
        lowest = latent
    windows, switch_step = _rotation_windows(rot.get("active_drug", []),
                                             rot.get("time_steps", []))

    rotation_kpis = {
        "available": True,
        "burden_reduction_pct": summary.get("burden_reduction_pct"),
        "monotherapy_final_burden": summary.get("monotherapy_final_burden"),
        "rotation_final_burden": summary.get("rotation_final_burden"),
        "relapse_delay_steps": summary.get("relapse_delay_steps"),
        "lowest_vaf_resistant_branch": None if lowest is None else {
            "clone_id": lowest["clone_id"],
            "name": lowest["name"],
            "baseline_vaf": lowest["vaf"],
            "baseline_ccf": lowest["ccf"],
            "monotherapy_final_share_pct": lowest["monotherapy_final_share_pct"],
            "rotation_final_share_pct": lowest["rotation_final_share_pct"],
            "mutated_genes": lowest["mutated_genes"][:10],
            "evidence_note": lowest["evidence_note"],
            "evidence_ref": lowest["evidence_ref"],
            "flag": ("LATENT RESISTANT POPULATION (seeded, not observed)"
                     if lowest.get("vaf") is None else "LOW-VAF RESISTANT BRANCH"),
        },
        "rotation_schedule": {
            "windows": windows,
            "switch_step": switch_step,
            "cycle_length": (windows[0]["length"] if windows else None),
            "drugs_used": sorted({w["drug"] for w in windows}),
            "total_steps": int(rot["time_steps"][-1]) if rot.get("time_steps") else None,
        },
        "latent_resistant_seeded": bool(sim_result.get("latent_resistant_seeded", False)),
        "interpretation": tree_payload["interpretation"],
    }
    return tree_payload, rotation_kpis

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
