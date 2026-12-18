from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls

# Canonical complement mapping for pyrimidine normalization (C/T centered)
_COMP = str.maketrans("ACGT", "TGCA")

# Standard 96 SBS channel order (matches COSMIC SBS files)
_BASES = ["A", "C", "G", "T"]
_SUBS = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
SBS96_CHANNELS = [
    f"{left}[{sub}]{right}"
    for sub in _SUBS
    for left in _BASES
    for right in _BASES
]


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _to_sbs96_channel(ref: str, alt: str, context: str) -> str | None:
    """Convert a single SNV and its flanking context into a COSMIC SBS96 channel."""
    if len(ref) != 1 or len(alt) != 1 or ref == alt:
        return None
    if ref not in "ACGT" or alt not in "ACGT":
        return None
    if not isinstance(context, str) or len(context) < 3:
        return None

    ctx = context.strip().upper()
    mid = len(ctx) // 2
    tri = ctx[mid - 1 : mid + 2]
    if len(tri) != 3 or any(b not in "ACGT" for b in tri):
        return None

    # Normalize to pyrimidine (C or T) reference orientation
    if ref in ("C", "T"):
        left, _, right = tri[0], tri[1], tri[2]
        n_ref, n_alt = ref, alt
    else:
        rc = _revcomp(tri)
        left, _, right = rc[0], rc[1], rc[2]
        n_ref = ref.translate(_COMP)
        n_alt = alt.translate(_COMP)

    return f"{left}[{n_ref}>{n_alt}]{right}"


def build_sbs96_counts(mutations: pd.DataFrame) -> pd.Series:
    """Count SNVs across all 96 trinucleotide channels."""
    counts = {ch: 0 for ch in SBS96_CHANNELS}
    snps = mutations[
        (mutations["variant_type"] == "SNP")
        & mutations["context"].notna()
    ]

    for ref, alt, ctx in zip(snps["ref"], snps["alt"], snps["context"]):
        ch = _to_sbs96_channel(str(ref), str(alt), str(ctx))
        if ch in counts:
            counts[ch] += 1

    return pd.Series(counts, name="count", dtype=float)


def load_cosmic_matrix(cosmic_path: str | Path = "data/cosmic/COSMIC_v3.4_SBS_GRCh38.txt") -> pd.DataFrame:
    """Load the COSMIC SBS96 signature matrix aligned to SBS96_CHANNELS."""
    path = Path(cosmic_path)
    if not path.exists():
        raise FileNotFoundError(f"COSMIC matrix not found: {path}")

    df = pd.read_csv(path, sep="\t", index_col=0)
    # Reindex to canonical 96 channels (fill missing with 0 defensively)
    return df.reindex(SBS96_CHANNELS).fillna(0.0)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def decompose_signatures(
    mutations: pd.DataFrame,
    cosmic_path: str | Path = "data/cosmic/COSMIC_v3.4_SBS_GRCh38.txt",
    min_contribution: float = 0.02,
    top_k: int = 8,
) -> dict:
    """
    Decompose a tumor's SBS96 mutation spectrum into COSMIC signatures via NNLS.
    Deterministic and offline.
    """
    spectrum = build_sbs96_counts(mutations)
    total_snvs = int(spectrum.sum())
    if total_snvs == 0:
        return {
            "total_snvs_with_context": 0,
            "cosine_similarity": 0.0,
            "top_signatures": [],
            "spectrum": spectrum.to_dict(),
            "warning": "No SNVs with valid trinucleotide context found.",
        }

    cosmic = load_cosmic_matrix(cosmic_path)
    W = cosmic.values  # shape (96, num_signatures)
    y = spectrum.values  # shape (96,)

    exposures, _ = nnls(W, y)
    recon = W @ exposures
    cos_sim = cosine_similarity(y, recon)

    total_exp = exposures.sum()
    weights = exposures / total_exp if total_exp > 0 else exposures

    sig_rows = []
    for name, count, weight in zip(cosmic.columns, exposures, weights):
        if weight >= min_contribution:
            sig_rows.append(
                {
                    "signature": name,
                    "estimated_mutations": round(float(count), 1),
                    "contribution_pct": round(float(weight * 100), 2),
                }
            )

    sig_rows.sort(key=lambda r: r["contribution_pct"], reverse=True)

    return {
        "total_snvs_with_context": total_snvs,
        "cosine_similarity": round(cos_sim, 4),
        "top_signatures": sig_rows[:top_k],
        "spectrum": spectrum.to_dict(),
        "source": str(Path(cosmic_path).name),
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.parser import parse_mutations

    muts = parse_mutations("data/cohort/data_mutations.txt")
    sample_id = muts["sample_id"].iloc[0]
    sample_muts = muts[muts["sample_id"] == sample_id]

    print(f"=== Cohort-wide decomposition ({muts['sample_id'].nunique()} samples) ===")
    cohort_res = decompose_signatures(muts)
    print(f"SNVs with context: {cohort_res['total_snvs_with_context']}")
    print(f"Cosine similarity: {cohort_res['cosine_similarity']} (source: {cohort_res['source']})")
    for row in cohort_res["top_signatures"]:
        print(f"  {row['signature']:<8} {row['contribution_pct']:>6.2f}%  (~{row['estimated_mutations']} muts)")

    print(f"\n=== Single sample: {sample_id} ===")
    sample_res = decompose_signatures(sample_muts)
    print(f"SNVs with context: {sample_res['total_snvs_with_context']}")
    print(f"Cosine similarity: {sample_res['cosine_similarity']}")
    for row in sample_res["top_signatures"]:
        print(f"  {row['signature']:<8} {row['contribution_pct']:>6.2f}%  (~{row['estimated_mutations']} muts)")
