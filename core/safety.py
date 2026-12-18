"""
Drug-Toxicity & Resistance Safety Checker (MED-03 / OncoEvoAI).

Two independent checks, both fully offline and deterministic:

1. **Resistance conflicts** - computed in ``core.evidence.annotate_safety_flags``
   and surfaced here so the dashboard has a single place to read safety state
   from.
2. **Pharmacogenomic / supportive-care flags** - a small curated table of genes
   whose variants are well known to affect drug metabolism or toxicity risk.

A critical caveat, stated here because it governs how the output must be read:
this pipeline analyses **somatic** variant calls. Pharmacogenomic toxicity risk
is a **germline** property. A somatic hit in one of these genes is therefore a
prompt to consider dedicated germline PGx testing - it is NOT evidence that the
patient carries a germline variant, and it must never be used to change a dose
on its own. Every flag is labelled accordingly and carries no star-allele call,
because star alleles cannot be determined from this data.
"""

from __future__ import annotations

FLAG_LABEL = "Research/Decision-Support Flag — verify germline testing"

# Curated, deliberately small, and limited to genes with CPIC/FDA-recognised
# drug-gene pairs in oncology supportive care. Each entry says which agents the
# gene bears on and what the clinical concern is. No dosing numbers are given:
# dose adjustment depends on the specific star allele / activity score, which
# this pipeline cannot determine from somatic calls.
PGX_GENES: dict[str, dict] = {
    "DPYD": {
        "category": "Fluoropyrimidine metabolism",
        "agents": ["5-Fluorouracil", "Capecitabine", "Tegafur"],
        "caution": (
            "DPYD deficiency markedly raises the risk of severe, occasionally fatal "
            "fluoropyrimidine toxicity (myelosuppression, mucositis, diarrhoea, "
            "hand-foot syndrome). Pre-treatment germline DPYD genotyping or uracil "
            "testing is recommended before 5-FU or capecitabine."
        ),
    },
    "UGT1A1": {
        "category": "Irinotecan glucuronidation",
        "agents": ["Irinotecan", "Sacituzumab govitecan", "Nilotinib"],
        "caution": (
            "Reduced-function UGT1A1 alleles (e.g. *28) impair SN-38 clearance and "
            "increase the risk of severe neutropenia and delayed diarrhoea with "
            "irinotecan-based regimens."
        ),
    },
    "TPMT": {
        "category": "Thiopurine metabolism",
        "agents": ["Mercaptopurine", "Azathioprine", "Thioguanine"],
        "caution": (
            "Low TPMT activity causes excessive active thioguanine nucleotide "
            "accumulation and life-threatening myelosuppression at conventional "
            "thiopurine doses."
        ),
    },
    "NUDT15": {
        "category": "Thiopurine metabolism",
        "agents": ["Mercaptopurine", "Azathioprine", "Thioguanine"],
        "caution": (
            "NUDT15 deficiency causes severe thiopurine-induced myelosuppression, "
            "independently of TPMT status. Particularly relevant in patients of East "
            "Asian and Hispanic ancestry."
        ),
    },
    "CYP2D6": {
        "category": "Tamoxifen activation / analgesia",
        "agents": ["Tamoxifen", "Codeine", "Tramadol", "Ondansetron"],
        "caution": (
            "CYP2D6 converts tamoxifen to endoxifen; poor metabolisers may achieve "
            "sub-therapeutic endoxifen. The same enzyme governs codeine and tramadol "
            "activation, affecting both analgesia and opioid toxicity risk."
        ),
    },
    "CYP2C19": {
        "category": "Prodrug activation",
        "agents": ["Clopidogrel", "Voriconazole", "Escitalopram"],
        "caution": (
            "Affects voriconazole exposure in antifungal prophylaxis and clopidogrel "
            "activation; relevant to supportive care alongside cancer therapy."
        ),
    },
    "G6PD": {
        "category": "Oxidative haemolysis risk",
        "agents": ["Rasburicase", "Dapsone", "Primaquine"],
        "caution": (
            "G6PD deficiency is a contraindication to rasburicase (used for tumour "
            "lysis syndrome) because of the risk of severe haemolysis and "
            "methaemoglobinaemia."
        ),
    },
    "SLCO1B1": {
        "category": "Transporter-mediated exposure",
        "agents": ["Methotrexate", "Statins"],
        "caution": (
            "Reduced SLCO1B1 transport slows methotrexate clearance, prolonging "
            "exposure and raising mucositis and myelosuppression risk."
        ),
    },
}


def check_pharmacogenomic_flags(mutations) -> list[dict]:
    """
    Return one entry per curated PGx gene that carries a variant in this sample.

    Matching is on gene symbol only. No star allele is called and no functional
    consequence is inferred: both would require germline genotyping that this
    somatic pipeline does not perform.
    """
    if mutations is None or getattr(mutations, "empty", True):
        return []
    if "gene" not in mutations.columns:
        return []

    genes = mutations["gene"].dropna().astype(str).str.upper()
    present = set(genes.unique())

    flags = []
    for gene, info in PGX_GENES.items():
        if gene not in present:
            continue
        sub = mutations[genes == gene]
        variants = []
        for _, row in sub.head(5).iterrows():
            consequence = row.get("consequence") if "consequence" in sub.columns else None
            vaf = row.get("vaf") if "vaf" in sub.columns else None
            variants.append({
                "consequence": None if consequence is None or str(consequence) == "nan" else str(consequence),
                "vaf": None if vaf is None or str(vaf) == "nan" else float(vaf),
            })
        flags.append({
            "gene": gene,
            "label": FLAG_LABEL,
            "category": info["category"],
            "agents": info["agents"],
            "caution": info["caution"],
            "variant_count": int(len(sub)),
            "variants": variants,
            "evidence_basis": "Curated CPIC/FDA drug-gene pair list (offline, no network call).",
        })

    flags.sort(key=lambda f: f["gene"])
    return flags


def run_safety_check(
    mutations=None,
    evidence_result: dict | None = None,
    clones_result: dict | None = None,
) -> dict:
    """
    Combine the resistance conflict guard with the offline PGx flags.

    ``evidence_result`` is expected to already carry ``resistance_conflicts``
    (``core.evidence.lookup_evidence`` adds it). If an older result is passed in
    without that key, the conflicts are recomputed here from its tumour board
    table so this function never silently reports "no conflicts" when it simply
    was not given them.
    """
    ev = evidence_result or {}
    conflicts = ev.get("resistance_conflicts")
    if conflicts is None:
        from core.evidence import annotate_safety_flags
        conflicts = annotate_safety_flags(
            ev.get("oncology_table") or [],
            ev.get("resistance_alerts") or [],
            mutations=mutations,
            clones_result=clones_result,
        )

    pgx_flags = check_pharmacogenomic_flags(mutations)

    hard = [c for c in conflicts if c.get("safety_flag") == "CONFLICT_RESISTANCE"]
    soft = [c for c in conflicts if c.get("safety_flag") == "CAUTION_SUBCLONAL_RESISTANCE"]

    # Rows that ARE resistance findings rather than opposed recommendations.
    # They also render a red badge, so the banner must account for them or the
    # table and the summary will appear to contradict each other.
    table = ev.get("oncology_table") or []
    standalone_resistance = [
        r for r in table if str(r.get("call", "")).upper().startswith("RESISTANCE")
    ]

    if hard:
        status = "CONFLICT_RESISTANCE"
    elif soft:
        status = "CAUTION_SUBCLONAL_RESISTANCE"
    elif pgx_flags or standalone_resistance:
        status = "REVIEW_FLAGS"
    else:
        status = "CLEAR"

    parts = []
    if hard:
        parts.append(
            f"{len(hard)} therapy recommendation(s) directly opposed by clonal resistance evidence"
        )
    if soft:
        parts.append(
            f"{len(soft)} opposed by resistance evidence confined to a subclonal population"
        )
    if standalone_resistance:
        parts.append(
            f"{len(standalone_resistance)} standalone resistance finding(s) listed in the table"
        )
    if pgx_flags:
        parts.append(
            f"{len(pgx_flags)} pharmacogenomic/supportive-care gene(s) flagged: "
            + ", ".join(f["gene"] for f in pgx_flags)
        )
    headline = "; ".join(parts) if parts else "No resistance conflicts or pharmacogenomic flags detected."

    return {
        "status": status,
        "headline": headline,
        "resistance_conflicts": conflicts,
        "conflict_counts": {
            "conflict": len(hard),
            "caution": len(soft),
            "standalone_resistance": len(standalone_resistance),
            "clear": sum(1 for r in table if r.get("safety_flag") == "CLEAR"),
        },
        "pgx_flags": pgx_flags,
        "pgx_label": FLAG_LABEL,
        "disclaimer": (
            "Somatic calls only. Pharmacogenomic toxicity risk is a germline property, "
            "so these flags indicate where dedicated germline testing should be "
            "considered; they are not germline results and must not be used to adjust "
            "a dose. All findings require molecular tumour board review."
        ),
    }
