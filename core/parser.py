from pathlib import Path
import numpy as np
import pandas as pd


STANDARD_COLUMNS = [
    "sample_id",
    "gene",
    "chrom",
    "pos",
    "ref",
    "alt",
    "variant_type",
    "consequence",
    "vaf",
    "alt_count",
    "ref_count",
    "context",
]

#: Consequences expected to change the protein product. Everything else
#: (Silent, Intron, UTR, IGR, RNA, Flank) is carried through the schema but
#: must not seed pathway or driver analysis: a silent substitution is not
#: evidence that a gene is disrupted. On the TCGA-ACC cohort this is the
#: difference between 11,660 and 7,475 variants.
IMPACTFUL_CONSEQUENCES = {
    "MISSENSE_MUTATION", "NONSENSE_MUTATION", "FRAME_SHIFT_DEL",
    "FRAME_SHIFT_INS", "SPLICE_SITE", "IN_FRAME_DEL", "IN_FRAME_INS",
    "NONSTOP_MUTATION", "TRANSLATION_START_SITE",
    # VEP / SnpEff spellings
    "MISSENSE_VARIANT", "STOP_GAINED", "FRAMESHIFT_VARIANT",
    "SPLICE_ACCEPTOR_VARIANT", "SPLICE_DONOR_VARIANT", "START_LOST",
    "STOP_LOST", "INFRAME_DELETION", "INFRAME_INSERTION",
    "PROTEIN_ALTERING_VARIANT",
}


def is_impactful(consequence) -> bool:
    """True when a consequence is expected to alter the protein product.

    An unrecognised or missing consequence returns False and should be
    reported, never treated as impactful by default.
    """
    if consequence is None:
        return False
    return str(consequence).strip().upper().replace("-", "_") in IMPACTFUL_CONSEQUENCES


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _parse_maf(path: Path, sample_id: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", comment="#", low_memory=False)
    if df.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    sid_col = _pick_col(df, ["Tumor_Sample_Barcode", "sample_id", "Sample"])
    gene_col = _pick_col(df, ["Hugo_Symbol", "gene", "Gene", "Gene_Symbol"])
    chrom_col = _pick_col(df, ["Chromosome", "chrom", "Chr"])
    pos_col = _pick_col(df, ["Start_Position", "Start_position", "pos", "Position"])
    ref_col = _pick_col(df, ["Reference_Allele", "ref", "Ref"])
    alt2_col = _pick_col(df, ["Tumor_Seq_Allele2", "alt", "Alt", "Variant_Allele"])
    alt1_col = _pick_col(df, ["Tumor_Seq_Allele1"])
    vtype_col = _pick_col(df, ["Variant_Type", "variant_type"])
    alt_cnt_col = _pick_col(df, ["t_alt_count", "alt_count", "n_alt_count"])
    ref_cnt_col = _pick_col(df, ["t_ref_count", "ref_count", "n_ref_count"])
    vaf_col = _pick_col(df, ["vaf", "t_vaf", "VAF", "Allele_Freq", "AF", "i_tumor_f"])
    ctx_col = _pick_col(df, ["CONTEXT", "context", "trinucleotide_context", "TriNuc_Context", "Flanking_Sequence"])
    csq_col = _pick_col(df, ["Variant_Classification", "Consequence", "Effect",
                             "Variant_Effect", "Annotation"])

    out = pd.DataFrame()
    out["sample_id"] = (
        df[sid_col].astype(str).str.strip()
        if sid_col
        else pd.Series([sample_id or path.stem] * len(df))
    )
    out["gene"] = df[gene_col].astype(str).str.strip().str.upper() if gene_col else "UNKNOWN"
    out["chrom"] = df[chrom_col].astype(str).str.replace("^chr", "", regex=True) if chrom_col else "NA"
    out["pos"] = pd.to_numeric(df[pos_col], errors="coerce").fillna(0).astype(int) if pos_col else 0
    out["ref"] = df[ref_col].astype(str).str.strip().str.upper() if ref_col else ""

    if alt2_col:
        alt_series = df[alt2_col].astype(str).str.strip().str.upper()
        if alt1_col:
            alt1 = df[alt1_col].astype(str).str.strip().str.upper()
            bad = alt_series.isin(["", "NAN", "."]) | (alt_series == out["ref"])
            alt_series = np.where(bad, alt1, alt_series)
        out["alt"] = pd.Series(alt_series, index=df.index)
    elif alt1_col:
        out["alt"] = df[alt1_col].astype(str).str.strip().str.upper()
    else:
        out["alt"] = ""

    if vtype_col:
        out["variant_type"] = df[vtype_col].astype(str).str.strip().str.upper()
    else:
        is_snp = (out["ref"].str.len() == 1) & (out["alt"].str.len() == 1) & (out["ref"] != out["alt"])
        out["variant_type"] = np.where(is_snp, "SNP", "OTHER")

    alt_cnt = pd.to_numeric(df[alt_cnt_col], errors="coerce") if alt_cnt_col else pd.Series(np.nan, index=df.index)
    ref_cnt = pd.to_numeric(df[ref_cnt_col], errors="coerce") if ref_cnt_col else pd.Series(np.nan, index=df.index)
    out["alt_count"] = alt_cnt
    out["ref_count"] = ref_cnt

    # Prefer direct VAF if counts are missing, otherwise compute alt / (alt + ref) without VAF cutoff
    total_depth = alt_cnt + ref_cnt
    computed_vaf = np.where(total_depth > 0, alt_cnt / total_depth, np.nan)
    if vaf_col:
        direct_vaf = pd.to_numeric(df[vaf_col], errors="coerce")
        # Convert percentage VAF (e.g., 42.0) to fraction (0.42) if needed
        direct_vaf = np.where(direct_vaf > 1.0, direct_vaf / 100.0, direct_vaf)
        out["vaf"] = np.where(np.isnan(computed_vaf), direct_vaf, computed_vaf)
    else:
        out["vaf"] = computed_vaf

    # Variant consequence drives impact filtering downstream. Without it a
    # silent mutation and a frameshift are indistinguishable, which is how
    # long passenger genes (TTN, MUC16) come to dominate pathway analysis.
    if csq_col:
        out["consequence"] = df[csq_col].astype(str).str.strip()
        out.loc[out["consequence"].isin(["", "nan", "NaN", "None", "."]), "consequence"] = None
    else:
        out["consequence"] = None

    out["context"] = df[ctx_col].astype(str).str.strip().str.upper() if ctx_col else None
    out.loc[out["context"].isin(["", "NAN", "NONE", "."]), "context"] = None

    if sample_id:
        out = out[out["sample_id"] == sample_id]

    return out[STANDARD_COLUMNS].reset_index(drop=True)


def _parse_vcf(path: Path, sample_id: str | None = None) -> pd.DataFrame:
    rows = []
    inferred_sample = sample_id or path.stem
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                parts = line.strip().split("\t")
                if len(parts) >= 10 and not sample_id:
                    inferred_sample = parts[9]
                continue
            parts = line.strip().split("\t")
            if len(parts) < 8:
                continue
            chrom, pos, _, ref, alt_field, _, _, info = parts[:8]
            alt = alt_field.split(",")[0].strip().upper()
            ref = ref.strip().upper()

            info_map = {}
            for item in info.split(";"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    info_map[k.upper()] = v

            gene = info_map.get("GENE", info_map.get("SYMBOL", "UNKNOWN")).split(",")[0].upper()
            context = info_map.get("CONTEXT", info_map.get("TRINUC", None))

            consequence = info_map.get("CONSEQUENCE", info_map.get("EFFECT"))
            if consequence is None:
                ann = info_map.get("ANN", info_map.get("CSQ"))
                if ann:
                    fields = ann.split(",")[0].split("|")
                    if len(fields) > 1:
                        consequence = fields[1]
            if consequence:
                consequence = consequence.split("&")[0].strip()

            alt_cnt, ref_cnt, vaf = np.nan, np.nan, np.nan
            if len(parts) >= 10:
                fmt_keys = parts[8].split(":")
                fmt_vals = parts[9].split(":")
                fmt = dict(zip(fmt_keys, fmt_vals))
                if "AD" in fmt and "," in fmt["AD"]:
                    ad = fmt["AD"].split(",")
                    try:
                        ref_cnt, alt_cnt = float(ad[0]), float(ad[1])
                        if ref_cnt + alt_cnt > 0:
                            vaf = alt_cnt / (ref_cnt + alt_cnt)
                    except ValueError:
                        pass
                if np.isnan(vaf) and "AF" in fmt:
                    try:
                        vaf = float(fmt["AF"].split(",")[0])
                    except ValueError:
                        pass
            if np.isnan(vaf) and "AF" in info_map:
                try:
                    vaf = float(info_map["AF"].split(",")[0])
                except ValueError:
                    pass

            vtype = "SNP" if (len(ref) == 1 and len(alt) == 1 and ref != alt) else "OTHER"
            rows.append(
                {
                    "sample_id": inferred_sample,
                    "gene": gene,
                    "chrom": chrom.replace("chr", ""),
                    "pos": int(pos) if pos.isdigit() else 0,
                    "ref": ref,
                    "alt": alt,
                    "variant_type": vtype,
                    "consequence": consequence,
                    "vaf": vaf,
                    "alt_count": alt_cnt,
                    "ref_count": ref_cnt,
                    "context": context,
                }
            )
    return pd.DataFrame(rows, columns=STANDARD_COLUMNS)


def parse_mutations(file_path: str | Path, sample_id: str | None = None) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Mutation file not found: {path}")
    if path.suffix.lower() == ".vcf":
        return _parse_vcf(path, sample_id=sample_id)
    return _parse_maf(path, sample_id=sample_id)


if __name__ == "__main__":
    df = parse_mutations("data/cohort/data_mutations.txt")
    print(f"Parsed {len(df)} mutations across {df['sample_id'].nunique()} samples.")
    print(f"Context available: {df['context'].notna().any()} | VAF min: {df['vaf'].min():.4f}")
    n_imp = int(df["consequence"].map(is_impactful).sum())
    print(f"Consequence present: {df['consequence'].notna().mean():.0%} | "
          f"protein-altering: {n_imp}/{len(df)}")
