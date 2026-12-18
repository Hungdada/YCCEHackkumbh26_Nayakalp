from collections import defaultdict
from pathlib import Path
import networkx as nx
import pandas as pd
from scipy.stats import hypergeom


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

    results.sort(key=lambda r: (r["p_value"], -r["hit_count"]))
    return results[:top_k]


def analyze_pathways(
    mutations: pd.DataFrame,
    ppi_graph: nx.Graph | None = None,
    sym_to_entrez: dict[str, str] | None = None,
    reactome_data: tuple | None = None,
    top_k: int = 10,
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

    mutated_genes = {
        str(g).upper()
        for g in mutations["gene"].dropna().unique()
        if str(g).upper() not in ("", "UNKNOWN", "NAN")
    }
    in_ppi = mutated_genes & set(ppi_graph.nodes())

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

    hub_targets = []
    for nbr, links in neighbor_hits.items():
        mut_partners = sorted({m for m, _ in links})
        avg_score = sum(w for _, w in links) / len(links)
        hub_targets.append(
            {
                "gene": nbr,
                "connected_mutated_count": len(mut_partners),
                "avg_ppi_score": round(avg_score, 3),
                "connected_mutated_genes": mut_partners,
            }
        )

    hub_targets.sort(
        key=lambda r: (r["connected_mutated_count"], r["avg_ppi_score"]),
        reverse=True,
    )
    top_hubs = hub_targets[:top_k]

    # 3. Network-propagated enrichment (mutated genes + top convergence hubs)
    propagated_genes = mutated_genes | {h["gene"] for h in top_hubs}
    network_pathways = _enrich_pathways(
        propagated_genes,
        sym_to_entrez,
        pathway_to_entrez,
        pathway_names,
        universe_entrez,
        top_k=top_k,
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
