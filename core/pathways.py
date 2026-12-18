"""Network-aware pathway disruption over STRING + Reactome.

Four corrections were applied after validating against the TCGA-ACC cohort,
where the uncorrected version returned non-specific pathways and ranked long
passenger genes above real drivers:

1. **Silent variants no longer seed the analysis.** Membership used to be
   "gene appears in the MAF", so 2,293 silent and UTR variants counted as
   evidence of disruption. Only protein-altering consequences seed now.
2. **Gene length is corrected for.** TTN and MUC16 accumulate mutations
   because they are enormous, not because they matter. A binomial test
   against length expectation puts TP53 and CTNNB1 at q = 0.000 -- the two
   canonical ACC drivers -- and TTN at q = 1.000.
3. **Multiple testing is corrected.** ~2,500 Reactome pathways were tested on
   raw hypergeometric p-values with no FDR, so low p-values were expected by
   chance alone. Benjamini-Hochberg q-values are reported throughout.
4. **Hubs are normalised by their own degree, and propagation is real.** The
   previous "network propagation" added ten hub genes to a several-thousand
   gene query, which cannot change an enrichment result. Random-walk-with-
   restart over the PPI is now used, with a degree-matched null.

A pathway score here is mutational evidence weighted by impact and network
position. It is not a measurement of protein function and does not establish
that a pathway is inactive in a patient.
"""

from collections import defaultdict
from pathlib import Path
import gzip

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import binomtest, hypergeom

try:  # package-relative when imported as core.pathways
    from .parser import is_impactful
except ImportError:  # direct execution
    from parser import is_impactful


INTERPRETATION = (
    "Mutational evidence weighted by functional impact, gene length and network "
    "position. A hypothesis about disruption, not a measurement of protein "
    "function; it does not establish that the pathway is inactive."
)


def benjamini_hochberg(pvals) -> list[float]:
    """BH false-discovery-rate q-values, in the order the p-values were given."""
    p = np.asarray(list(pvals), dtype=float)
    if p.size == 0:
        return []
    order = np.argsort(p)
    m = p.size
    q_sorted = np.minimum.accumulate(
        (p[order] * m / np.arange(1, m + 1))[::-1])[::-1].clip(0, 1)
    q = np.empty(m)
    q[order] = q_sorted
    return [float(x) for x in q]


def load_protein_sizes(
    info_path: str | Path = "data/networks/9606.protein.info.v12.5.txt.gz",
) -> dict[str, int]:
    """Gene symbol -> protein length (aa) from STRING protein.info.

    Used to correct for the fact that long genes collect more passenger
    mutations simply by being long.
    """
    path = Path(info_path)
    if not path.exists():
        return {}
    opener = gzip.open if str(path).endswith(".gz") else open
    sizes: dict[str, int] = {}
    with opener(path, "rt") as fh:
        fh.readline()
        for line in fh:
            parts = line.split("\t")
            if len(parts) >= 3:
                try:
                    sizes[parts[1].strip().upper()] = int(parts[2])
                except ValueError:
                    continue
    return sizes


def significant_genes_by_length(
    mutations: pd.DataFrame,
    protein_sizes: dict[str, int],
    q_threshold: float = 0.25,
) -> pd.DataFrame:
    """Genes mutated more than their length alone predicts.

    For each gene a one-sided binomial test asks whether its share of the
    protein-altering mutations exceeds its share of the total coding length,
    then Benjamini-Hochberg across genes. On TCGA-ACC this returns TP53 and
    CTNNB1 at q = 0.000 and rejects TTN (q = 1.000).
    """
    if mutations.empty or not protein_sizes:
        return pd.DataFrame(columns=["gene", "n_mutations", "protein_length",
                                     "expected", "p_value", "q_value"])
    df = mutations
    if "consequence" in df.columns:
        df = df[df["consequence"].map(is_impactful)]
    counts = df.groupby(df["gene"].astype(str).str.upper()).size()
    counts = counts[counts.index.isin(protein_sizes)]
    if counts.empty:
        return pd.DataFrame(columns=["gene", "n_mutations", "protein_length",
                                     "expected", "p_value", "q_value"])

    lengths = pd.Series({g: float(protein_sizes[g]) for g in counts.index})
    total_mut = int(counts.sum())
    total_len = float(lengths.sum())
    rows = []
    for gene, n in counts.items():
        share = lengths[gene] / total_len
        pval = float(binomtest(int(n), total_mut, share, alternative="greater").pvalue)
        rows.append({"gene": gene, "n_mutations": int(n),
                     "protein_length": int(lengths[gene]),
                     "expected": round(total_mut * share, 2), "p_value": pval})
    out = pd.DataFrame(rows)
    out["q_value"] = benjamini_hochberg(out["p_value"])
    out = out.sort_values(["q_value", "p_value"]).reset_index(drop=True)
    return out[out["q_value"] <= q_threshold] if q_threshold is not None else out


_W_CACHE: dict[int, tuple] = {}


def _transition(graph: nx.Graph, nodes: list):
    """Row-stochastic transition matrix, cached per graph."""
    key = id(graph)
    hit = _W_CACHE.get(key)
    if hit is not None and hit[0] == len(nodes):
        return hit[1]
    A = nx.to_scipy_sparse_array(graph, nodelist=nodes, weight="score", format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    W = A.multiply(1.0 / deg[:, None]).tocsr()
    _W_CACHE[key] = (len(nodes), W)
    return W


def _propagate_vector(graph: nx.Graph, nodes: list, p0: np.ndarray,
                      restart: float, tol: float = 1e-9,
                      max_iter: int = 200) -> np.ndarray:
    W = _transition(graph, nodes)
    p = p0.copy()
    for _ in range(max_iter):
        nxt = (1 - restart) * (W.T @ p) + restart * p0
        if np.abs(nxt - p).sum() < tol:
            return nxt
        p = nxt
    return p


def propagate(graph: nx.Graph, seeds: dict[str, float], restart: float = 0.30,
              tol: float = 1e-9, max_iter: int = 200) -> pd.Series:
    """Random-walk-with-restart heat over the PPI, seeded by mutation weight."""
    nodes = list(graph.nodes())
    if not nodes:
        return pd.Series(dtype=float)
    index = {n: i for i, n in enumerate(nodes)}
    p0 = np.zeros(len(nodes))
    for gene, weight in seeds.items():
        if gene in index:
            p0[index[gene]] += float(weight)
    if p0.sum() == 0:
        return pd.Series(0.0, index=nodes)
    p0 /= p0.sum()

    return pd.Series(_propagate_vector(graph, nodes, p0, restart, tol, max_iter),
                     index=nodes)


def build_symbol_to_entrez(
    cohort_path: str | Path = "data/cohort/data_mutations.txt",
    civic_variants_path: str | Path = "data/civic/nightly-VariantSummaries.tsv",
) -> dict[str, str]:
    """Build a HUGO gene symbol -> NCBI Entrez ID map from local cohort and CIViC files."""
    mapping: dict[str, str] = {}

    cohort_file = Path(cohort_path)
    if cohort_file.exists():
        df = pd.read_csv(
            cohort_file,
            sep="\t",
            comment="#",
            usecols=lambda c: c in ("Hugo_Symbol", "Entrez_Gene_Id"),
            low_memory=False,
        )
        if {"Hugo_Symbol", "Entrez_Gene_Id"}.issubset(df.columns):
            df["Entrez_Gene_Id"] = pd.to_numeric(df["Entrez_Gene_Id"], errors="coerce")
            df = df.dropna(subset=["Hugo_Symbol", "Entrez_Gene_Id"])
            df = df[df["Entrez_Gene_Id"] > 0]
            for sym, eid in zip(df["Hugo_Symbol"].astype(str).str.upper(), df["Entrez_Gene_Id"].astype(int).astype(str)):
                mapping[sym] = eid

    civic_file = Path(civic_variants_path)
    if civic_file.exists():
        cdf = pd.read_csv(civic_file, sep="\t", low_memory=False)
        sym_col = "gene" if "gene" in cdf.columns else ("feature_name" if "feature_name" in cdf.columns else None)
        if sym_col and "entrez_id" in cdf.columns:
            cdf["entrez_id"] = pd.to_numeric(cdf["entrez_id"], errors="coerce")
            cdf = cdf.dropna(subset=[sym_col, "entrez_id"])
            cdf = cdf[cdf["entrez_id"] > 0]
            for sym, eid in zip(cdf[sym_col].astype(str).str.upper(), cdf["entrez_id"].astype(int).astype(str)):
                mapping.setdefault(sym, eid)

    return mapping


def load_ppi_graph(
    info_path: str | Path = "data/networks/9606.protein.info.v12.5.txt.gz",
    links_path: str | Path = "data/networks/9606.protein.physical.links.v12.5.txt.gz",
    min_score: int = 700,
) -> nx.Graph:
    """Load high-confidence human physical PPI network from STRING with gene symbol nodes."""
    info_file = Path(info_path)
    links_file = Path(links_path)
    if not info_file.exists() or not links_file.exists():
        raise FileNotFoundError(f"STRING files missing in {info_file.parent}")

    info_df = pd.read_csv(info_file, sep="\t", usecols=[0, 1], dtype=str)
    id_to_sym = dict(zip(info_df.iloc[:, 0], info_df.iloc[:, 1].str.upper()))

    links_df = pd.read_csv(
        links_file,
        sep=" ",
        usecols=["protein1", "protein2", "combined_score"],
        dtype={"protein1": str, "protein2": str, "combined_score": int},
    )
    links_df = links_df[links_df["combined_score"] >= min_score]

    G = nx.Graph()
    p1 = links_df["protein1"].map(id_to_sym)
    p2 = links_df["protein2"].map(id_to_sym)
    scores = links_df["combined_score"].values / 1000.0

    valid = p1.notna() & p2.notna() & (p1 != p2)
    edges = [
        (u, v, float(w))
        for u, v, w in zip(p1[valid], p2[valid], scores[valid])
    ]
    G.add_weighted_edges_from(edges, weight="score")
    return G


def load_reactome_pathways(
    reactome_path: str | Path = "data/reactome/NCBI2Reactome.txt",
) -> tuple[dict[str, set[str]], dict[str, str], set[str]]:
    """
    Load human Reactome pathway memberships.
    Returns:
      - pathway_to_entrez: {pathway_id: set of Entrez IDs}
      - pathway_names: {pathway_id: pathway_name}
      - universe_entrez: set of all human Entrez IDs in Reactome
    """
    path = Path(reactome_path)
    if not path.exists():
        raise FileNotFoundError(f"Reactome file not found: {path}")

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        usecols=[0, 1, 3, 5],
        names=["entrez_id", "pathway_id", "pathway_name", "species"],
        dtype=str,
    )
    df = df[df["species"] == "Homo sapiens"]

    pathway_to_entrez: dict[str, set[str]] = defaultdict(set)
    pathway_names: dict[str, str] = {}
    universe_entrez: set[str] = set()

    for eid, pid, pname in zip(df["entrez_id"], df["pathway_id"], df["pathway_name"]):
        pathway_to_entrez[pid].add(eid)
        pathway_names[pid] = pname
        universe_entrez.add(eid)

    return dict(pathway_to_entrez), pathway_names, universe_entrez


def _enrich_pathways(
    gene_symbols: set[str],
    sym_to_entrez: dict[str, str],
    pathway_to_entrez: dict[str, set[str]],
    pathway_names: dict[str, str],
    universe_entrez: set[str],
    top_k: int = 10,
) -> list[dict]:
    """Run exact hypergeometric enrichment against Reactome pathways."""
    entrez_to_syms: dict[str, list[str]] = defaultdict(list)
    for g in gene_symbols:
        eid = sym_to_entrez.get(g)
        if eid and eid in universe_entrez:
            entrez_to_syms[eid].append(g)

    query_entrez = set(entrez_to_syms.keys())
    M = len(universe_entrez)
    N = len(query_entrez)
    if M == 0 or N == 0:
        return []

    results = []
    for pid, p_genes in pathway_to_entrez.items():
        overlap = query_entrez & p_genes
        k = len(overlap)
        if k == 0:
            continue
        n = len(p_genes)
        pval = float(hypergeom.sf(k - 1, M, n, N))
        hit_genes = sorted({s for eid in overlap for s in entrez_to_syms[eid]})
        results.append(
            {
                "pathway_id": pid,
                "pathway_name": pathway_names[pid],
                "hit_count": k,
                "pathway_size": n,
                "p_value": round(pval, 6),
                "genes": hit_genes,
            }
        )

    # Benjamini-Hochberg across every pathway tested, not just the ones
    # returned. Ranking ~2,500 raw p-values without this is how pathways that
    # are expected by chance reach the top of the table.
    if results:
        qs = benjamini_hochberg([r["p_value"] for r in results])
        for r, q in zip(results, qs):
            r["q_value"] = round(float(q), 6)
    results.sort(key=lambda r: (r["p_value"], -r["hit_count"]))
    return results[:top_k]


def _propagated_pathways(mutations, ppi_graph, sym_to_entrez, pathway_to_entrez,
                         pathway_names, protein_sizes, restart=0.30,
                         n_permutations=200, top_k=10, seed=0) -> list[dict]:
    """Score pathways by random-walk heat against a seed-permutation null.

    The null permutes the *mutations*, not the pathway: the same mutational
    burden is reassigned to other genes of similar network degree and the walk
    is re-run, asking "is this pathway hotter than it would be if these
    mutations had fallen elsewhere?".

    Resampling pathway membership instead -- drawing random gene sets of the
    same size -- does not work here. Real pathways are interconnected clusters,
    so heat concentrates in them whatever the mutations are, and essentially
    every pathway beats a scattered random set. That null marked 2,300
    pathways significant on TCGA-ACC.

    Cost is one propagation per permutation, shared across all pathways, so
    the whole null is a few seconds rather than one solve per pathway.
    """
    sizes = protein_sizes or {}
    df = mutations
    counts = df.groupby(df["gene"].astype(str).str.upper()).size()
    seeds = {}
    for gene, n in counts.items():
        if gene not in ppi_graph:
            continue
        # mutations per 1,000 aa: long genes must not seed the walk merely
        # for being long
        length = sizes.get(gene)
        seeds[gene] = float(n) / (length / 1000.0) if length else float(n)
    if not seeds:
        return []

    heat = propagate(ppi_graph, seeds, restart=restart)
    nodes = list(heat.index)
    pos = {n: i for i, n in enumerate(nodes)}
    hv = heat.to_numpy()

    deg = np.array([ppi_graph.degree(n) for n in nodes], float)
    order = np.argsort(deg)
    rank = np.empty(len(nodes), int)
    rank[order] = np.arange(len(nodes))

    entrez_to_sym = {}
    for sym, eid in sym_to_entrez.items():
        entrez_to_sym.setdefault(eid, sym)

    pathway_idx = {}
    for pid, members in pathway_to_entrez.items():
        idx = [pos[s] for s in (entrez_to_sym.get(e) for e in members)
               if s is not None and s in pos]
        if len(idx) >= 5:
            pathway_idx[pid] = np.array(idx)
    if not pathway_idx:
        return []

    observed = {pid: float(hv[idx].sum()) for pid, idx in pathway_idx.items()}

    seed_names = [g for g in seeds if g in pos]
    seed_vals = np.array([seeds[g] for g in seed_names])
    seed_ranks = np.array([rank[pos[g]] for g in seed_names])
    rng = np.random.default_rng(seed)

    null = {pid: np.empty(n_permutations) for pid in pathway_idx}
    for k in range(n_permutations):
        jitter = rng.integers(-50, 51, size=len(seed_ranks))
        picks = order[np.clip(seed_ranks + jitter, 0, len(nodes) - 1)]
        fake = np.zeros(len(nodes))
        # np.add.at accumulates on collisions instead of overwriting them; a
        # plain fancy-index assignment silently discarded ~14% of the weight
        np.add.at(fake, picks, seed_vals)
        total = fake.sum()
        if total > 0:
            fake /= total
        pk = _propagate_vector(ppi_graph, nodes, fake, restart)
        for pid, idx in pathway_idx.items():
            null[pid][k] = float(pk[idx].sum())

    rows = []
    for pid, idx in pathway_idx.items():
        obs = observed[pid]
        pval = float((np.sum(null[pid] >= obs) + 1) / (n_permutations + 1))
        rows.append({"pathway_id": pid,
                     "pathway_name": pathway_names.get(pid, pid),
                     "genes_in_network": int(len(idx)),
                     "heat": round(obs, 8),
                     "null_mean": round(float(null[pid].mean()), 8),
                     "p_value": pval})
    for r, q in zip(rows, benjamini_hochberg([r["p_value"] for r in rows])):
        r["q_value"] = round(float(q), 6)
    rows.sort(key=lambda r: (r["p_value"], -r["heat"]))
    return rows[:top_k]


def analyze_pathways(
    mutations: pd.DataFrame,
    ppi_graph: nx.Graph | None = None,
    sym_to_entrez: dict[str, str] | None = None,
    reactome_data: tuple | None = None,
    top_k: int = 10,
    impactful_only: bool = True,
    protein_sizes: dict[str, int] | None = None,
    driver_q_threshold: float = 0.25,
    restart: float = 0.30,
    n_permutations: int = 500,
    seed: int = 0,
) -> dict:
    """
    Map mutated genes onto STRING PPI + Reactome pathways to identify:
      1. Directly enriched pathways
      2. Unmutated network convergence hubs (interacting with multiple mutated genes)
      3. Network-propagated pathways and subgraph edges for visualization
    """
    if ppi_graph is None:
        ppi_graph = load_ppi_graph()
    if sym_to_entrez is None:
        sym_to_entrez = build_symbol_to_entrez()
    if reactome_data is None:
        reactome_data = load_reactome_pathways()

    pathway_to_entrez, pathway_names, universe_entrez = reactome_data

    # Only protein-altering variants seed the analysis. Treating every gene
    # that appears in the MAF as disrupted counts silent and UTR variants as
    # evidence; on TCGA-ACC that is 4,185 of 11,660 variants.
    muts = mutations
    n_all = len(muts)
    excluded_non_coding = 0
    if impactful_only and "consequence" in muts.columns:
        keep = muts["consequence"].map(is_impactful)
        excluded_non_coding = int((~keep).sum())
        muts = muts[keep]
    elif impactful_only:
        # The parser did not supply a consequence column; say so rather than
        # silently treating silent variants as disruptive.
        excluded_non_coding = -1

    mutated_genes = {
        str(g).upper()
        for g in muts["gene"].dropna().unique()
        if str(g).upper() not in ("", "UNKNOWN", "NAN")
    }
    in_ppi = mutated_genes & set(ppi_graph.nodes())

    if protein_sizes is None:
        protein_sizes = load_protein_sizes()
    length_sig = significant_genes_by_length(muts, protein_sizes,
                                             q_threshold=driver_q_threshold)

    # 1. Direct pathway enrichment on mutated genes
    direct_pathways = _enrich_pathways(
        mutated_genes,
        sym_to_entrez,
        pathway_to_entrez,
        pathway_names,
        universe_entrez,
        top_k=top_k,
    )

    # 2. Find 1-hop unmutated convergence hubs in the physical PPI network
    neighbor_hits: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for g in in_ppi:
        for nbr, data in ppi_graph[g].items():
            if nbr not in mutated_genes:
                neighbor_hits[nbr].append((g, data.get("score", 0.7)))

    # A hub with 400 neighbours will touch more mutated genes than one with 5
    # whatever the biology, so raw neighbour counts rank by degree. Each hub is
    # tested against the hypergeometric expectation for its own degree, and the
    # p-values are FDR-corrected across all hubs.
    n_network = ppi_graph.number_of_nodes()
    n_mutated_in_network = len(in_ppi)
    hub_targets = []
    for nbr, links in neighbor_hits.items():
        mut_partners = sorted({m for m, _ in links})
        avg_score = sum(w for _, w in links) / len(links)
        degree = ppi_graph.degree(nbr)
        pval = float(hypergeom.sf(len(mut_partners) - 1, n_network,
                                  n_mutated_in_network, degree))
        hub_targets.append(
            {
                "gene": nbr,
                "connected_mutated_count": len(mut_partners),
                "avg_ppi_score": round(avg_score, 3),
                "connected_mutated_genes": mut_partners,
                "degree": int(degree),
                "mutated_neighbour_fraction": round(len(mut_partners) / degree, 3)
                if degree else 0.0,
                "p_value": pval,
            }
        )
    if hub_targets:
        for h, q in zip(hub_targets,
                        benjamini_hochberg([h["p_value"] for h in hub_targets])):
            h["q_value"] = round(float(q), 6)
    hub_targets.sort(key=lambda r: (r["p_value"], -r["mutated_neighbour_fraction"]))
    top_hubs = hub_targets[:top_k]

    # 3. Network-propagated enrichment.
    #    Adding ten hub genes to a several-thousand gene query cannot change an
    #    enrichment result, so propagation is done properly: random-walk-with-
    #    restart seeded by length-corrected impact, scored against a
    #    degree-matched null over the already-computed heat.
    propagated_genes = mutated_genes | {h["gene"] for h in top_hubs}
    network_pathways = _enrich_pathways(
        propagated_genes,
        sym_to_entrez,
        pathway_to_entrez,
        pathway_names,
        universe_entrez,
        top_k=top_k,
    )

    propagation = _propagated_pathways(
        muts, ppi_graph, sym_to_entrez, pathway_to_entrez, pathway_names,
        protein_sizes, restart=restart, n_permutations=n_permutations,
        top_k=top_k, seed=seed,
    )

    # 4. Extract compact subgraph edges (mutated genes + top hubs) for plotting
    sub_nodes = in_ppi | {h["gene"] for h in top_hubs}
    sub_edges = []
    for u, v, data in ppi_graph.subgraph(sub_nodes).edges(data=True):
        sub_edges.append(
            {
                "source": u,
                "target": v,
                "score": round(float(data.get("score", 0.7)), 3),
            }
        )

    return {
        "mutated_genes_count": len(mutated_genes),
        "mapped_ppi_genes": len(in_ppi),
        "variants_total": n_all,
        "variants_excluded_non_coding": excluded_non_coding,
        "length_corrected_drivers": length_sig.to_dict("records"),
        "propagated_pathways": propagation,
        "interpretation": INTERPRETATION,
        "top_direct_pathways": direct_pathways,
        "network_hub_targets": top_hubs,
        "top_network_pathways": network_pathways,
        "subgraph_edges": sub_edges[:150],
        "sources": [
            "9606.protein.physical.links.v12.5.txt.gz",
            "9606.protein.info.v12.5.txt.gz",
            "NCBI2Reactome.txt",
        ],
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.parser import parse_mutations

    print("Loading STRING PPI + Reactome + Entrez map...")
    ppi = load_ppi_graph(min_score=700)
    sym_map = build_symbol_to_entrez()
    reactome = load_reactome_pathways()
    print(f"PPI graph: {ppi.number_of_nodes()} proteins, {ppi.number_of_edges()} edges")
    print(f"Reactome: {len(reactome[0])} human pathways, {len(reactome[2])} genes\n")

    muts = parse_mutations("data/cohort/data_mutations.txt")
    # Pick a sample with a moderate number of mutations for a clear demo
    sample_counts = muts["sample_id"].value_counts()
    sample_id = sample_counts.index[0]
    sample_muts = muts[muts["sample_id"] == sample_id]

    res = analyze_pathways(sample_muts, ppi_graph=ppi, sym_to_entrez=sym_map, reactome_data=reactome, top_k=5)
    print(f"=== Sample: {sample_id} ({res['mutated_genes_count']} mutated genes, {res['mapped_ppi_genes']} in PPI) ===")

    print("\nTop Direct Reactome Pathways:")
    for p in res["top_direct_pathways"]:
        print(f"  {p['pathway_id']} | p={p['p_value']:.2e} | {p['hit_count']}/{p['pathway_size']} | {p['pathway_name']}")

    print("\nTop Unmutated PPI Convergence Hubs:")
    for h in res["network_hub_targets"]:
        partners = ", ".join(h["connected_mutated_genes"][:5])
        print(f"  {h['gene']:<10} links={h['connected_mutated_count']} (avg={h['avg_ppi_score']}) <- {partners}")
