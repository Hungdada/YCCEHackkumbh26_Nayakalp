from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
import tempfile

import networkx as nx
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.parser import parse_mutations
from core.signatures import decompose_signatures
from core.pathways import (
    load_ppi_graph,
    build_symbol_to_entrez,
    load_reactome_pathways,
    analyze_pathways,
)
from core.clones import build_clone_tree_payload, estimate_clones, simulate_therapy
from core.safety import run_safety_check
from core.soap import generate_soap_note
from core.evidence import baseline_top10_comparison, load_civic_tables, lookup_evidence
from core.fishplot import render_fishplot_base64

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load reference databases and default cohort once at server startup."""
    STATE["ppi_graph"] = load_ppi_graph(min_score=700)
    STATE["sym_to_entrez"] = build_symbol_to_entrez()
    STATE["reactome_data"] = load_reactome_pathways()
    STATE["civic_db"] = load_civic_tables()

    cohort_path = ROOT / "data" / "cohort" / "data_mutations.txt"
    STATE["cohort_df"] = parse_mutations(cohort_path) if cohort_path.exists() else None

    eval_json = ROOT / "eval" / "eval_results.json"
    if eval_json.exists():
        STATE["cohort_summary"] = json.loads(eval_json.read_text(encoding="utf-8")).get("summary", {})
    else:
        STATE["cohort_summary"] = {}

    yield
    STATE.clear()


app = FastAPI(title="MED-03 Cancer Genomics Pipeline", lifespan=lifespan)


def _build_network_layout(mutated_genes: set[str], path_res: dict) -> dict:
    """Compute a 2D spring layout for mutated genes + top PPI convergence hubs."""
    edges = path_res.get("subgraph_edges", [])[:120]
    hub_set = {h["gene"] for h in path_res.get("network_hub_targets", [])}
    if not edges:
        return {"nodes": [], "edges": []}

    G = nx.Graph()
    for e in edges:
        G.add_edge(e["source"], e["target"], score=e["score"])

    pos = nx.spring_layout(G, seed=42, k=0.6)
    nodes = []
    for n in G.nodes():
        x, y = pos[n]
        role = "hub" if n in hub_set and n not in mutated_genes else "mutated"
        nodes.append(
            {
                "id": n,
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "degree": int(G.degree(n)),
                "role": role,
            }
        )

    edge_coords = []
    for u, v, d in G.edges(data=True):
        edge_coords.append(
            {
                "x0": round(float(pos[u][0]), 4),
                "y0": round(float(pos[u][1]), 4),
                "x1": round(float(pos[v][0]), 4),
                "y1": round(float(pos[v][1]), 4),
                "score": d.get("score", 0.7),
            }
        )
    return {"nodes": nodes, "edges": edge_coords}


def _run_pipeline(df, label: str) -> dict:
    """Run all 4 core modules + PyFish rendering on a standardized mutation DataFrame."""
    sig_res = decompose_signatures(df)
    path_res = analyze_pathways(
        df,
        ppi_graph=STATE["ppi_graph"],
        sym_to_entrez=STATE["sym_to_entrez"],
        reactome_data=STATE["reactome_data"],
        top_k=8,
    )
    clone_res = estimate_clones(df)
    sim_res = simulate_therapy(clone_res) if clone_res["num_clones"] > 0 else {}

    fishplots = {}
    if sim_res and "monotherapy" in sim_res:
        try:
            fishplots["monotherapy"] = render_fishplot_base64(
                sim_res, mode="monotherapy", title=f"{label} — Monotherapy"
            )
            fishplots["rotation"] = render_fishplot_base64(
                sim_res, mode="rotation", title=f"{label} — Drug Rotation"
            )
        except Exception:
            fishplots = {}

    ev_res = lookup_evidence(
        df,
        civic_db=STATE["civic_db"],
        pathways_result=path_res,
        signatures_result=sig_res,
        clones_result=clone_res,
        top_k=10,
    )

    # Presentation payloads for the Overview & Forecast tab. Built from the
    # clustering and Lotka-Volterra outputs plus CIViC alerts, so they carry no
    # sample-specific assumptions and work on any uploaded .maf.
    clone_tree, rotation_kpis = {}, {}
    if sim_res and "monotherapy" in sim_res:
        try:
            clone_tree, rotation_kpis = build_clone_tree_payload(clone_res, sim_res, ev_res)
        except Exception:
            clone_tree, rotation_kpis = {}, {}

    mutated_set = {str(g).upper() for g in df["gene"].dropna().unique()}
    net_layout = _build_network_layout(mutated_set, path_res)
    safety_res = run_safety_check(
        mutations=df, evidence_result=ev_res, clones_result=clone_res
    )
    baseline_res = baseline_top10_comparison(df, ev_res)

    result = {
        "sample_label": label,
        "mutation_count": int(len(df)),
        "unique_genes": int(len(mutated_set)),
        "signatures": sig_res,
        "pathways": path_res,
        "network_layout": net_layout,
        "clones": clone_res,
        "simulation": sim_res,
        "rotation_kpis": rotation_kpis,
        "clone_tree": clone_tree,
        "fishplots": fishplots,
        "evidence": ev_res,
        "safety": safety_res,
        "baseline_top10": baseline_res,
    }
    # Cache the most recent result so /api/soap can build a note without paying
    # for the full pipeline again. Single-user local dashboard, so one slot.
    STATE["last_result"] = result
    return result


# Uploads are restricted to MAF and VCF. The extension is only the first gate:
# a file renamed to .maf proves nothing, so the header is also inspected and
# must look like the format it claims. The cohort file loaded at startup
# (data/cohort/data_mutations.txt) does not pass through here.
ALLOWED_UPLOAD_SUFFIXES = (".maf", ".vcf")
_UPLOAD_SUFFIX_HELP = "Upload a .maf or .vcf file."

# Any one of these in the header line is enough to call it a MAF.
_MAF_HEADER_MARKERS = (
    "hugo_symbol", "tumor_sample_barcode", "chromosome",
    "start_position", "reference_allele", "tumor_seq_allele2",
)


def _check_upload_suffix(filename: str, role: str = "") -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        shown = suffix or "no extension"
        prefix = (role + ": ") if role else ""
        raise HTTPException(
            status_code=400,
            detail=f"{prefix}{shown} is not accepted. {_UPLOAD_SUFFIX_HELP}",
        )
    return suffix


def _check_upload_content(path: Path, suffix: str, role: str = "") -> None:
    """Confirm the file really is the format its extension claims."""
    prefix = (role + ": ") if role else ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = [fh.readline() for _ in range(200)]
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"{prefix}could not read the file ({exc}).")

    if suffix == ".vcf":
        for line in head:
            low = line.strip().lower()
            if low.startswith("##fileformat=vcf") or low.startswith("#chrom"):
                return
        raise HTTPException(
            status_code=400,
            detail=(f"{prefix}this does not look like a VCF: no '##fileformat=VCF' "
                    "or '#CHROM' header line was found."),
        )

    # MAF: first non-comment, non-blank line is the column header.
    for line in head:
        if not line.strip() or line.startswith("#"):
            continue
        cols = {c.strip().strip('"').lower() for c in line.rstrip("\n").split("\t")}
        if cols & set(_MAF_HEADER_MARKERS):
            return
        break
    raise HTTPException(
        status_code=400,
        detail=(f"{prefix}this does not look like a MAF: the header has none of "
                "Hugo_Symbol, Chromosome, Start_Position, Reference_Allele, "
                "Tumor_Seq_Allele2 or Tumor_Sample_Barcode."),
    )


@app.post("/api/soap")
def build_soap_note(payload: dict = Body(default={})):
    """
    Grounded SOAP note for the active sample.

    Body: {"sample_id": str|null, "patient_context": str,
           "llm_backend": "deterministic"|"ollama"|"medgemma"}
    With no sample_id the most recently analysed result is reused, which is what
    the dashboard does after an upload, since an uploaded file has no cohort id.
    """
    sample_id = (payload or {}).get("sample_id") or ""
    patient_context = str((payload or {}).get("patient_context") or "")
    llm_backend = str((payload or {}).get("llm_backend") or "deterministic")
    # Older callers sent use_local_llm=true; keep them working.
    if (payload or {}).get("use_local_llm") and llm_backend == "deterministic":
        llm_backend = "ollama"

    if sample_id:
        df = STATE.get("cohort_df")
        if df is None:
            raise HTTPException(status_code=404, detail="Cohort mutation file not loaded.")
        sub = df[df["sample_id"] == sample_id]
        if sub.empty:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")
        pipeline_result = _run_pipeline(sub, sample_id)
    else:
        pipeline_result = STATE.get("last_result")
        if not pipeline_result:
            raise HTTPException(
                status_code=400,
                detail="No analysis available yet. Analyse a sample or upload a file first.",
            )

    return generate_soap_note(
        pipeline_result,
        patient_context=patient_context,
        llm_backend=llm_backend,
    )


@app.get("/plotly.min.js")
def serve_plotly_js():
    return Response(content=get_plotlyjs(), media_type="application/javascript")


@app.get("/api/samples")
def list_samples():
    df = STATE.get("cohort_df")
    if df is None or df.empty:
        return {"samples": [], "cohort_summary": STATE.get("cohort_summary", {})}

    counts = df["sample_id"].value_counts()
    samples = [{"sample_id": sid, "mutation_count": int(cnt)} for sid, cnt in counts.items()]
    return {"samples": samples, "cohort_summary": STATE.get("cohort_summary", {})}


@app.get("/api/analyze/sample/{sample_id}")
def analyze_cohort_sample(sample_id: str):
    df = STATE.get("cohort_df")
    if df is None:
        raise HTTPException(status_code=404, detail="Cohort mutation file not loaded.")
    sub = df[df["sample_id"] == sample_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")
    return _run_pipeline(sub, sample_id)


@app.post("/api/analyze/upload")
async def analyze_uploaded_file(file: UploadFile = File(...)):
    suffix = _check_upload_suffix(file.filename)

    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        _check_upload_content(tmp_path, suffix)
        df = parse_mutations(tmp_path)
        if df.empty:
            raise HTTPException(status_code=400, detail="No valid mutations parsed from uploaded file.")
        first_sid = df["sample_id"].iloc[0]
        if df["sample_id"].nunique() > 1:
            df = df[df["sample_id"] == first_sid]
        return _run_pipeline(df, f"{file.filename} ({first_sid})")
    finally:
        tmp_path.unlink(missing_ok=True)


async def _pipeline_from_upload(file: UploadFile, role: str) -> tuple:
    """
    Parse one uploaded file and run the existing pipeline over it.

    Returns the pipeline result AND the parsed frame: the comparison needs the
    full observed gene set, which the result itself only carries as a count.
    """
    suffix = _check_upload_suffix(file.filename, role)
    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        _check_upload_content(tmp_path, suffix, role)
        df = parse_mutations(tmp_path)
        if df.empty:
            raise HTTPException(status_code=400, detail=f"{role}: no valid mutations parsed.")
        first_sid = df["sample_id"].iloc[0]
        if df["sample_id"].nunique() > 1:
            df = df[df["sample_id"] == first_sid]
        return _run_pipeline(df, f"{file.filename} ({first_sid})"), df
    finally:
        tmp_path.unlink(missing_ok=True)


def _observed_genes(df) -> set:
    """Every gene actually called in the file, not just actionable or pathway ones."""
    if df is None or getattr(df, "empty", True) or "gene" not in df.columns:
        return set()
    return {
        g for g in df["gene"].dropna().astype(str).str.upper().unique()
        if g not in ("", "UNKNOWN", "NAN")
    }


def _top_signature(result: dict) -> dict:
    sigs = ((result or {}).get("signatures") or {}).get("top_signatures") or []
    if not sigs:
        return {"signature": None, "contribution_pct": None}
    return {
        "signature": sigs[0].get("signature"),
        "contribution_pct": sigs[0].get("contribution_pct"),
    }


def _clone_snapshot(result: dict) -> dict:
    clones = (result or {}).get("clones") or {}
    rows = clones.get("clones") or []
    top = rows[0] if rows else {}
    return {
        "num_clones": clones.get("num_clones"),
        "shannon_diversity": clones.get("shannon_diversity"),
        "top_clone_id": top.get("clone_id"),
        "top_clone_role": top.get("role"),
        "top_clone_mean_vaf": top.get("mean_vaf"),
        "estimated_purity": clones.get("estimated_purity"),
    }


def _delta(after, before):
    """Numeric difference, or None when either side is missing."""
    if after is None or before is None:
        return None
    try:
        return round(float(after) - float(before), 4)
    except (TypeError, ValueError):
        return None


@app.post("/api/compare")
async def compare_biopsies(
    baseline: UploadFile = File(...),
    followup: UploadFile = File(...),
):
    """
    Longitudinal comparison of two biopsies from the same patient.

    Runs the existing single-sample pipeline over each file and reports what
    moved between them. Gene sets are compared as observed calls: a gene absent
    from the follow-up is reported as "no longer called", which is not the same
    as proven eradication (coverage and purity differ between biopsies), and the
    response says so.
    """
    # _run_pipeline caches into STATE["last_result"] for /api/soap. A comparison
    # must not quietly repoint the SOAP note at the follow-up file, so the
    # caller's cached result is restored afterwards.
    cached = STATE.get("last_result")
    try:
        base_res, base_df = await _pipeline_from_upload(baseline, "Baseline file")
        follow_res, follow_df = await _pipeline_from_upload(followup, "Follow-up file")
    finally:
        if cached is not None:
            STATE["last_result"] = cached

    base_genes = {
        str(g).upper()
        for g in ((base_res.get("evidence") or {}).get("actionable_mutated_genes") or [])
    }
    follow_genes = {
        str(g).upper()
        for g in ((follow_res.get("evidence") or {}).get("actionable_mutated_genes") or [])
    }
    # The full observed gene sets, straight from the parsed calls. Deriving them
    # from pathway membership instead would silently drop any gene that is in no
    # top pathway and not actionable, understating what actually changed.
    base_all = _observed_genes(base_df)
    follow_all = _observed_genes(follow_df)

    base_sig, follow_sig = _top_signature(base_res), _top_signature(follow_res)
    base_clone, follow_clone = _clone_snapshot(base_res), _clone_snapshot(follow_res)

    sig_shifted = bool(
        base_sig["signature"] and follow_sig["signature"]
        and base_sig["signature"] != follow_sig["signature"]
    )

    return {
        "baseline_label": base_res.get("sample_label"),
        "followup_label": follow_res.get("sample_label"),
        "mutation_burden": {
            "baseline": base_res.get("mutation_count"),
            "followup": follow_res.get("mutation_count"),
            "delta": _delta(follow_res.get("mutation_count"), base_res.get("mutation_count")),
            "baseline_unique_genes": base_res.get("unique_genes"),
            "followup_unique_genes": follow_res.get("unique_genes"),
            "unique_genes_delta": _delta(follow_res.get("unique_genes"), base_res.get("unique_genes")),
        },
        "gene_changes": {
            "gained": sorted(follow_all - base_all),
            "cleared": sorted(base_all - follow_all),
            "retained_count": len(base_all & follow_all),
            "gained_count": len(follow_all - base_all),
            "cleared_count": len(base_all - follow_all),
            "gained_actionable": sorted(follow_genes - base_genes),
            "cleared_actionable": sorted(base_genes - follow_genes),
        },
        "signature_shift": {
            "baseline": base_sig,
            "followup": follow_sig,
            "shifted": sig_shifted,
            "label": (
                f"{base_sig['signature']} -> {follow_sig['signature']}"
                if base_sig["signature"] and follow_sig["signature"]
                else "Not resolved in one or both biopsies"
            ),
            "contribution_delta": _delta(
                follow_sig["contribution_pct"], base_sig["contribution_pct"]
            ) if not sig_shifted else None,
        },
        "clonal_shift": {
            "baseline": base_clone,
            "followup": follow_clone,
            "num_clones_delta": _delta(follow_clone["num_clones"], base_clone["num_clones"]),
            "shannon_delta": _delta(
                follow_clone["shannon_diversity"], base_clone["shannon_diversity"]
            ),
            "top_clone_vaf_delta": _delta(
                follow_clone["top_clone_mean_vaf"], base_clone["top_clone_mean_vaf"]
            ),
        },
        "caveat": (
            "Gene-level gains and losses are differences in what was called in each "
            "file. Sequencing depth, panel content and tumour purity differ between "
            "biopsies, so a gene absent at follow-up was not necessarily eradicated, "
            "and a gene gained may have been present below the detection limit at "
            "baseline. Interpret alongside the coverage of both assays."
        ),
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MED-03 | Clinical Oncology &amp; Clonal Intelligence</title>
  <script src="/plotly.min.js"></script>
  <style>
    :root {
      /* ---- Surfaces -------------------------------------------------------
         Obsidian hero void, then a distinctly lighter clinical workspace, so
         the transition from atmosphere to data reads as a change of room. */
      --void: #050608;
      --bg: #090c11;
      --surface: #11161f;
      --card: rgba(17, 22, 31, 0.9);
      --card-hover: rgba(24, 31, 43, 0.96);
      --border: rgba(255, 255, 255, 0.08);
      --border-strong: rgba(59, 130, 246, 0.42);

      /* ---- Text ----------------------------------------------------------- */
      --text: #f5f7fa;
      --muted: #9aa4b2;

      /* ---- Semantic vocabulary -------------------------------------------
         One meaning per colour across hero, charts, trees, PyFish and badges. */
      --accent: #3b82f6;        /* trunk / founding / baseline */
      --accent-2: #38bdf8;      /* pathway convergence / neutral accent */
      --green: #10b981;         /* sensitive / suppressed / rotation */
      --red: #ef4444;           /* resistant / relapse risk / alert */
      --amber: #f59e0b;         /* caution */

      /* ---- Typography -----------------------------------------------------
         Local stacks only: no webfont request, so nothing can fail offline. */
      --font-sans: "Inter", "SF Pro Display", "Segoe UI Variable Display",
                   "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
      --font-mono: "SF Mono", "JetBrains Mono", "Cascadia Mono", "Roboto Mono",
                   ui-monospace, Menlo, Consolas, "Liberation Mono", monospace;

      /* Shared clone palette -- the single source of truth for clone colour.
         Used by the forecast tree, the burden chart, the clone legend and the
         fishplot caption chips, so a clone is the same colour in every tab.
         JS reads these via getComputedStyle into CLONE_PALETTE; do not
         hardcode these hexes anywhere else. */
      --clone-trunk: #3b82f6;      /* Trunk clone, PyFish ID 0 */
      --clone-sensitive: #10b981;  /* Sensitive branch */
      --clone-resistant: #ef4444;  /* Resistant branch */
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--font-sans);
      color: var(--text);
      background: var(--bg);
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
      -moz-osx-font-smoothing: grayscale;
      /* Numbers must align vertically down every column during a board review:
         tabular figures are set once here and inherited everywhere. */
      font-variant-numeric: tabular-nums lining-nums;
      font-feature-settings: "tnum" 1, "lnum" 1, "cv11" 1;
    }
    /* Any element that renders a measurement inherits the monospace stack and
       tabular figures, so a VAF never shifts column between rows. */
    code, pre, .mono, .ck-val, .cmp-val, .kpi-val,
    td, th, .badge, .sf-badge, .soap-note code {
      font-variant-numeric: tabular-nums lining-nums;
    }
    code, pre, .mono { font-family: var(--font-mono); }

    /* ====================================================================== */
    /* HERO — cinematic front door. Everything below .workspace-anchor is the  */
    /* clinical workspace and keeps its original density.                     */
    /* ====================================================================== */
    #hero {
      position: relative; min-height: 100vh; width: 100%;
      background:
        radial-gradient(ellipse 60% 50% at 50% 42%, rgba(59, 130, 246, 0.10), transparent 70%),
        radial-gradient(ellipse 90% 70% at 50% 50%, rgba(10, 14, 22, 0.0), rgba(5, 6, 8, 0.85) 75%),
        var(--void);
      display: flex; flex-direction: column; overflow: hidden;
    }
    /* Vignette: keeps the void from reading as flat #000. */
    #hero::after {
      content: ""; position: absolute; inset: 0; pointer-events: none;
      background: radial-gradient(ellipse 75% 65% at 50% 45%, transparent 45%, rgba(0, 0, 0, 0.72) 100%);
      z-index: 3;
    }
    #heroCanvas {
      position: absolute; inset: 0; width: 100%; height: 100%;
      z-index: 1; display: block;
    }

    /* ---- Top navigation ---- */
    .hero-nav {
      position: relative; z-index: 5;
      display: flex; align-items: center; justify-content: space-between;
      gap: 20px; padding: 22px 34px;
    }
    /* Same display stack and tracking as the hero headline, so the wordmark
       reads as part of the same typographic system. No text-transform: the
       capitalisation of OncoEvoAI is meaningful. */
    .hero-wordmark {
      font-family: var(--font-sans);
      font-size: 16px; font-weight: 600; letter-spacing: -0.03em;
      color: var(--text); white-space: nowrap;
    }
    .nav-pill {
      display: flex; align-items: center; gap: 2px;
      padding: 5px; border-radius: 999px;
      background: rgba(255, 255, 255, 0.045);
      border: 1px solid rgba(255, 255, 255, 0.09);
      backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    }
    .nav-pill a {
      padding: 7px 15px; border-radius: 999px; text-decoration: none;
      font-size: 12.5px; font-weight: 500; color: var(--muted);
      letter-spacing: -0.01em; white-space: nowrap;
      transition: color 0.18s ease, background 0.18s ease;
    }
    .nav-pill a:hover { color: var(--text); background: rgba(255, 255, 255, 0.07); }
    .nav-cta {
      padding: 9px 19px; border-radius: 999px; border: none; cursor: pointer;
      background: #ffffff; color: #05070c;
      font-family: var(--font-sans); font-size: 12.5px; font-weight: 600;
      letter-spacing: -0.01em; white-space: nowrap;
      transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.18s ease;
    }
    .nav-cta:hover { transform: translateY(-1px); box-shadow: 0 8px 26px rgba(255, 255, 255, 0.18); }

    /* ---- Editorial block ---- */
    .hero-editorial {
      position: relative; z-index: 4; text-align: center;
      padding: clamp(10px, 2.2vh, 26px) 24px 0;
      max-width: 1020px; margin: 0 auto; pointer-events: none;
    }
    .hero-editorial > * { pointer-events: auto; }
    .hero-headline {
      margin: 0 0 18px; font-weight: 300;
      font-size: clamp(25px, 3.5vw, 45px); line-height: 1.16;
      letter-spacing: -0.03em; color: var(--text);
      text-wrap: balance;
    }
    .hero-headline em {
      font-style: normal; font-weight: 500;
      background: linear-gradient(100deg, #93c5fd 0%, #38bdf8 42%, #6ee7b7 100%);
      -webkit-background-clip: text; background-clip: text;
      -webkit-text-fill-color: transparent; color: transparent;
    }
    .hero-sub {
      margin: 0 auto 26px; max-width: 580px;
      font-family: var(--font-mono); font-size: 12.5px; line-height: 1.65;
      color: var(--muted); letter-spacing: -0.01em;
    }
    .hero-actions { display: flex; align-items: center; justify-content: center; }
    .hero-primary {
      padding: 12px 26px; border-radius: 999px; border: none; cursor: pointer;
      background: #ffffff; color: #05070c;
      font-family: var(--font-sans); font-size: 13.5px; font-weight: 600; letter-spacing: -0.01em;
      transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease;
    }
    .hero-primary:hover { transform: translateY(-2px); box-shadow: 0 14px 38px rgba(255, 255, 255, 0.2); }

    /* ---- Bottom stage strip ---- */
    .stage-strip {
      position: relative; z-index: 4; margin-top: auto;
      display: flex; align-items: center; justify-content: center;
      gap: clamp(10px, 3.4vw, 46px); flex-wrap: wrap;
      padding: 0 24px clamp(22px, 4vh, 40px);
    }
    .stage-step {
      display: flex; align-items: center; gap: 9px;
      background: none; border: none; cursor: pointer; padding: 7px 4px;
      color: rgba(154, 164, 178, 0.75); font-family: var(--font-sans);
      font-size: 11px; font-weight: 500; letter-spacing: 0.04em; text-transform: uppercase;
      white-space: nowrap; transition: color 0.2s ease;
    }
    .stage-dot {
      width: 6px; height: 6px; border-radius: 50%;
      background: rgba(154, 164, 178, 0.4);
      box-shadow: 0 0 0 0 rgba(59, 130, 246, 0);
      transition: background 0.2s ease, box-shadow 0.25s ease, transform 0.2s ease;
    }
    .stage-step:hover { color: var(--text); }
    .stage-step:hover .stage-dot {
      background: var(--accent-2); transform: scale(1.35);
      box-shadow: 0 0 0 5px rgba(56, 189, 248, 0.14);
    }
    .stage-rule { width: clamp(14px, 3vw, 44px); height: 1px; background: rgba(255, 255, 255, 0.1); }

    /* Staggered load choreography. Elements start displaced and settle. */
    .reveal { opacity: 0; transform: translateY(14px); }
    .hero-ready .reveal {
      opacity: 1; transform: translateY(0);
      transition: opacity 0.75s ease, transform 0.75s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .hero-ready .r1 { transition-delay: 0.62s; }
    .hero-ready .r2 { transition-delay: 0.74s; }
    .hero-ready .r3 { transition-delay: 0.86s; }
    .hero-ready .r4 { transition-delay: 0.98s; }
    .hero-ready .r5 { transition-delay: 1.10s; }

    @media (prefers-reduced-motion: reduce) {
      .reveal, .hero-ready .reveal { opacity: 1; transform: none; transition: none; }
      .hero-primary:hover, .nav-cta:hover { transform: none; }
    }
    @media (max-width: 1080px) {
      .nav-pill { display: none; }     /* the stage strip still reaches every section */
      .hero-nav { padding: 18px 22px; }
    }
    @media (max-width: 880px) {
      .stage-rule { display: none; }
      .stage-strip { gap: 8px 18px; }
      .stage-step { font-size: 10px; padding: 5px 2px; }
    }
    @media (max-width: 560px) {
      .hero-sub { font-size: 11.5px; }
      .hero-actions { gap: 14px; }
    }


    header {
      position: sticky; top: 0; z-index: 40;
      padding: 14px 26px;
      border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between;
      background: rgba(7, 13, 26, 0.86);
      backdrop-filter: blur(12px);
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-dot {
      width: 11px; height: 11px; border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 0 4px rgba(52,211,153,0.18), 0 0 14px rgba(52,211,153,0.8);
    }
    .brand h1 {
      margin: 0; font-family: var(--font-sans);
      font-size: 1.3rem; font-weight: 600; letter-spacing: -0.02em;
      line-height: 1.2; color: var(--text);
    }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    select, input[type="file"], input[type="text"], button {
      background: rgba(15, 25, 45, 0.9);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 0.85rem;
      transition: all 0.16s ease;
    }
    select:hover, input[type="text"]:focus, input[type="file"]:hover { border-color: var(--border-strong); outline: none; }
    button {
      background: linear-gradient(135deg, #38bdf8, #6366f1);
      color: #06101f; font-weight: 700; border: none; cursor: pointer;
    }
    button:hover { transform: translateY(-1px); box-shadow: 0 6px 18px rgba(56,189,248,0.28); }
    button.ghost {
      background: rgba(30, 41, 59, 0.75);
      color: var(--text);
      border: 1px solid var(--border);
      font-weight: 600;
    }
    button.ghost.active, button.ghost:hover {
      border-color: var(--accent);
      color: #e0f2fe;
      background: rgba(56, 189, 248, 0.16);
      box-shadow: none;
    }

    main { max-width: 1460px; margin: 0 auto; padding: 18px 26px 48px; }

    /* Loading bar */
    #statusBar {
      display: flex; align-items: center; justify-content: space-between;
      gap: 12px; margin-bottom: 14px; font-size: 0.82rem; color: var(--muted);
    }
    .pill-status {
      display: inline-flex; align-items: center; gap: 7px;
      padding: 4px 10px; border-radius: 999px;
      background: rgba(56, 189, 248, 0.1);
      border: 1px solid rgba(56, 189, 248, 0.28);
      color: #bae6fd; font-weight: 600;
    }
    .pulse {
      width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
      animation: pulse 1.4s infinite ease-in-out;
    }
    @keyframes pulse { 0%, 100% { opacity: 0.35; transform: scale(0.9); } 50% { opacity: 1; transform: scale(1.2); } }

    /* Tabs */
    /* ---- Longitudinal Biopsy Comparison --------------------------------- */
    #compareSection summary {
      cursor: pointer; list-style: none; display: flex; align-items: center;
      justify-content: space-between; gap: 12px;
    }
    #compareSection summary::-webkit-details-marker { display: none; }
    /* Rotate only the arrow glyph: rotating the whole span mirrors the word. */
    #compareSection summary .chev {
      color: var(--muted); font-size: 12px;
      display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
    }
    #compareSection summary .chev-icon {
      display: inline-block; transition: transform 0.18s ease;
    }
    #compareSection[open] summary .chev-icon { transform: rotate(180deg); }
    #compareSection summary .chev-text::after { content: "expand"; }
    #compareSection[open] summary .chev-text::after { content: "collapse"; }
    .cmp-pickers {
      display: flex; flex-wrap: wrap; gap: 14px; align-items: flex-end;
      margin: 16px 0 6px;
    }
    .cmp-field { flex: 1 1 280px; min-width: 240px; }
    .cmp-field label {
      display: block; font-size: 12px; letter-spacing: 0.04em;
      text-transform: uppercase; color: var(--muted); margin-bottom: 6px;
    }
    .cmp-field input[type="file"] {
      width: 100%; background: rgba(8, 15, 30, 0.9); color: var(--text);
      border: 1px solid var(--border); border-radius: 9px;
      padding: 8px 10px; font-size: 12.5px;
    }
    .cmp-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
      gap: 12px; margin-top: 16px;
    }
    .cmp-card {
      background: rgba(8, 15, 30, 0.7); border: 1px solid var(--border);
      border-left: 3px solid var(--accent); border-radius: 10px; padding: 12px 14px;
    }
    .cmp-card.up   { border-left-color: var(--red); }
    .cmp-card.down { border-left-color: var(--green); }
    .cmp-card.flat { border-left-color: var(--muted); }
    .cmp-label {
      font-size: 10.5px; letter-spacing: 0.07em; text-transform: uppercase;
      color: var(--muted); margin-bottom: 7px;
    }
    .cmp-val { font-size: 1.45rem; font-weight: 800; color: var(--text); line-height: 1.15; }
    .cmp-val.up { color: var(--red); } .cmp-val.down { color: var(--green); }
    .cmp-sub { font-size: 12px; color: var(--muted); margin-top: 6px; line-height: 1.5; }
    .cmp-genes {
      margin-top: 14px; display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px;
    }
    .cmp-genebox {
      background: rgba(8, 15, 30, 0.7); border: 1px solid var(--border);
      border-radius: 10px; padding: 12px 14px; max-height: 190px; overflow-y: auto;
    }
    .cmp-genebox h4 {
      margin: 0 0 8px; font-size: 11.5px; letter-spacing: 0.06em;
      text-transform: uppercase;
    }
    .cmp-genebox.gained h4 { color: var(--red); }
    .cmp-genebox.cleared h4 { color: var(--green); }
    .cmp-chip {
      display: inline-block; font-size: 11px; padding: 2px 8px; margin: 0 4px 4px 0;
      border-radius: 999px; background: rgba(148, 163, 184, 0.12);
      border: 1px solid var(--border); color: #cbd5e1;
    }
    .cmp-note { font-size: 12px; color: var(--muted); margin-top: 12px; line-height: 1.55; }

    /* ---- Workspace: a deliberately different room from the hero -------- */
    #workspace {
      position: relative;
      background:
        linear-gradient(180deg, var(--void) 0%, var(--bg) 150px),
        var(--bg);
    }
    /* Hairline that marks the threshold between atmosphere and data. */
    #workspace::before {
      content: ""; position: absolute; top: 0; left: 0; right: 0; height: 1px;
      background: linear-gradient(90deg, transparent, rgba(59,130,246,0.45), transparent);
    }
    #workspace header {
      position: sticky; top: 0; z-index: 30;
      background: rgba(9, 12, 17, 0.82);
      backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
      border-bottom: 1px solid var(--border);
    }
    #workspace .card, #workspace .panel {
      background: var(--surface);
      border-color: var(--border);
    }
    /* Clinical prose stays comfortable over a long review session. */
    #workspace p, #workspace li, #workspace td { line-height: 1.55; }
    #workspace td, #workspace th { font-size: 13px; }

    /* Calm scroll-linked reveal for workspace sections. Opacity and a small
       translate only: nothing that can shift layout or cause a reflow. */
    .ws-reveal { opacity: 0; transform: translateY(12px); }
    .ws-reveal.ws-in {
      opacity: 1; transform: none;
      transition: opacity 0.6s ease, transform 0.6s cubic-bezier(0.22, 1, 0.36, 1);
    }
    @media (prefers-reduced-motion: reduce) {
      .ws-reveal, .ws-reveal.ws-in { opacity: 1; transform: none; transition: none; }
    }

    /* ---- Safety & Conflict Alerts --------------------------------------- */
    .safety-banner {
      display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: flex-start;
      border-radius: 10px; padding: 11px 15px; margin-bottom: 13px;
      border: 1px solid var(--border); background: rgba(8, 15, 30, 0.6);
      font-size: 13px; line-height: 1.55;
    }
    .safety-banner.clear    { border-color: rgba(52, 211, 153, 0.38); background: rgba(52, 211, 153, 0.07); }
    .safety-banner.caution  { border-color: rgba(251, 191, 36, 0.42);  background: rgba(251, 191, 36, 0.08); }
    .safety-banner.conflict { border-color: rgba(251, 113, 133, 0.45); background: rgba(251, 113, 133, 0.09); }
    .safety-banner .sb-title {
      font-weight: 800; letter-spacing: 0.03em; text-transform: uppercase;
      font-size: 11.5px; white-space: nowrap;
    }
    .safety-banner.clear    .sb-title { color: var(--green); }
    .safety-banner.caution  .sb-title { color: var(--amber); }
    .safety-banner.conflict .sb-title { color: var(--red); }
    .safety-banner .sb-body { flex: 1 1 320px; color: #dbe4f0; }
    .safety-banner .sb-note { color: var(--muted); font-size: 12px; margin-top: 5px; }
    .safety-banner ul { margin: 6px 0 0; padding-left: 18px; }
    .safety-banner li { margin-bottom: 3px; }

    /* Safety badge in the tumour board table. Colours are the dashboard
       palette: green CLEAR, amber subclonal caution, red hard conflict. */
    .sf-badge {
      display: inline-block; padding: 3px 9px; border-radius: 999px;
      font-size: 10.5px; font-weight: 800; letter-spacing: 0.03em;
      white-space: nowrap; cursor: help;
    }
    .sf-clear    { background: rgba(52, 211, 153, 0.15); color: var(--green);    border: 1px solid rgba(52, 211, 153, 0.36); }
    .sf-caution  { background: rgba(251, 191, 36, 0.15); color: var(--amber);    border: 1px solid rgba(251, 191, 36, 0.4); }
    .sf-conflict { background: rgba(251, 113, 133, 0.15); color: var(--red);     border: 1px solid rgba(251, 113, 133, 0.42); }

    /* ---- Clinical SOAP Note -------------------------------------------- */
    /* A quick-jump anchor, not a tab: it must never get .tab-btn, because the
       top-level tab handler clears .active on every .tab-btn and would hide
       sections. The SOAP card is deliberately NOT a .sec-block either, so it
       stays visible on every tab and this link always has a target. */
    .nav-jump {
      background: transparent; border: 1px dashed var(--border-strong);
      color: var(--accent); font-weight: 600; font-size: 13px;
      padding: 7px 14px; border-radius: 8px; cursor: pointer;
      text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
      transition: background 0.15s ease, color 0.15s ease;
    }
    .nav-jump:hover { background: rgba(56, 189, 248, 0.12); color: var(--text); }
    .soap-controls {
      display: grid;
      grid-template-columns: minmax(280px, 1fr) auto;
      gap: 18px 20px;
      align-items: end;
      margin: 4px 0 22px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--border);
    }
    .soap-ctx { min-width: 0; }
    .soap-ctx label, .soap-engine label {
      display: block; font-size: 11px; letter-spacing: 0.06em;
      text-transform: uppercase; color: var(--muted); margin-bottom: 8px;
    }
    .soap-ctx textarea {
      width: 100%; min-height: 62px; resize: vertical;
      background: rgba(5, 8, 14, 0.7); color: var(--text);
      border: 1px solid var(--border); border-radius: 10px;
      padding: 11px 13px; font-family: inherit; font-size: 13px; line-height: 1.6;
      box-sizing: border-box;
    }
    .soap-ctx textarea:focus { outline: none; border-color: var(--border-strong); }
    .soap-actions {
      display: flex; align-items: end; gap: 12px; flex-wrap: wrap;
    }
    .soap-engine { display: flex; flex-direction: column; }
    .soap-engine select {
      background: rgba(5, 8, 14, 0.7); color: var(--text);
      border: 1px solid var(--border); border-radius: 10px;
      padding: 11px 13px; font-family: inherit; font-size: 13px; min-width: 236px;
    }
    .soap-engine select:focus { outline: none; border-color: var(--border-strong); }
    .soap-badge {
      display: inline-flex; align-items: center; gap: 6px;
      font-size: 11px; font-weight: 700; letter-spacing: 0.04em;
      padding: 6px 12px; border-radius: 999px; white-space: nowrap;
    }
    .soap-badge.offline { background: rgba(16, 185, 129, 0.13); color: var(--green); border: 1px solid rgba(16, 185, 129, 0.34); }
    .soap-badge.llm     { background: rgba(59, 130, 246, 0.15); color: #93c5fd; border: 1px solid rgba(59, 130, 246, 0.4); }
    .soap-badge.warn    { background: rgba(245, 158, 11, 0.14); color: var(--amber); border: 1px solid rgba(245, 158, 11, 0.4); }
    .soap-badge.pending { background: rgba(154, 164, 178, 0.1); color: var(--muted); border: 1px solid var(--border); }

    /* The note itself: generous measure and clear separation between sections,
       which is what makes a dense clinical summary scannable. */
    .soap-note {
      background: rgba(5, 8, 14, 0.55); border: 1px solid var(--border);
      border-radius: 12px; padding: 26px 30px; max-height: 660px; overflow-y: auto;
      font-size: 13.5px; line-height: 1.65; color: #dbe4f0;
    }
    .soap-note h3 {
      margin: 30px 0 12px; font-size: 11px; letter-spacing: 0.1em;
      text-transform: uppercase; color: var(--accent-2); font-weight: 700;
      border-bottom: 1px solid var(--border); padding-bottom: 9px;
    }
    .soap-note h3:first-child { margin-top: 0; }
    .soap-note p { margin: 0 0 11px; }
    .soap-note ul { margin: 8px 0 16px; padding-left: 20px; }
    .soap-note li { margin-bottom: 7px; padding-left: 3px; }
    .soap-note strong { color: var(--text); font-weight: 600; }
    .soap-note em { color: #cbd5e1; font-style: normal; }
    .soap-note code {
      background: rgba(56, 189, 248, 0.09); color: var(--accent-2);
      padding: 1px 6px; border-radius: 4px; font-size: 12px;
    }
    .soap-note blockquote {
      margin: 14px 0; padding: 10px 16px; border-left: 2px solid var(--amber);
      background: rgba(245, 158, 11, 0.06); color: #e8d9b0;
    }
    @media (max-width: 880px) {
      .soap-controls { grid-template-columns: 1fr; }
      .soap-note { padding: 20px 18px; }
    }

    .soap-meta { font-size: 12px; color: var(--muted); margin-top: 14px; line-height: 1.55; }

    .tabs {
      display: flex; flex-wrap: wrap; gap: 8px;
      margin-bottom: 18px;
      padding: 6px;
      background: rgba(15, 25, 45, 0.7);
      border: 1px solid var(--border);
      border-radius: 11px;
      width: fit-content;
    }
    .tab-btn {
      background: transparent; color: var(--muted); border: none;
      padding: 7px 14px; border-radius: 8px; font-weight: 600; font-size: 0.83rem; cursor: pointer;
    }
    .tab-btn:hover { color: var(--text); transform: none; box-shadow: none; }
    .tab-btn.active {
      background: rgba(56, 189, 248, 0.18);
      color: #e0f2fe;
      border: 1px solid rgba(56, 189, 248, 0.35);
    }

    /* KPIs */
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 13px; margin-bottom: 18px; }
    .kpi {
      position: relative; overflow: hidden;
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px 16px;
      transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .kpi:hover { transform: translateY(-2px); border-color: var(--border-strong); }
    .kpi::before {
      content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3px;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      opacity: 0.85;
    }
    .kpi.kpi-green::before { background: linear-gradient(90deg, #34d399, #10b981); }
    .kpi.kpi-amber::before { background: linear-gradient(90deg, #fbbf24, #f59e0b); }
    .kpi .label { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.7px; font-weight: 600; }
    .kpi .val { font-size: 1.48rem; font-weight: 800; margin-top: 6px; letter-spacing: -0.3px; }
    .kpi .sub { font-size: 0.74rem; color: var(--muted); margin-top: 3px; }

    /* Cards & grids */
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 16px; margin-bottom: 16px; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
      box-shadow: 0 10px 28px rgba(0,0,0,0.24);
      transition: border-color 0.18s ease;
    }
    .card:hover { border-color: rgba(148, 163, 184, 0.3); }
    .card-head {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
      margin-bottom: 12px;
    }
    .card h2 { margin: 0; font-size: 0.98rem; font-weight: 700; color: #e2e8f0; letter-spacing: 0.1px; }
    .card h2 span.tag {
      display: inline-block; margin-right: 7px; padding: 2px 7px; border-radius: 5px;
      background: rgba(56,189,248,0.14); color: var(--accent); font-size: 0.72rem; font-weight: 700;
    }
    .chart { width: 100%; height: 320px; }
    .chart-tree { width: 100%; height: 330px; }

    /* Forecast strip inside clonal tree card */
    .forecast-strip {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;
      margin-top: 12px;
    }
    .f-box {
      padding: 12px 14px; border-radius: 10px;
      background: rgba(15, 23, 42, 0.75);
      border: 1px solid var(--border);
    }
    .f-box.mono { border-left: 3px solid var(--red); }
    .f-box.rot { border-left: 3px solid var(--green); }
    .f-box .f-title { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); font-weight: 700; }
    .f-box .f-val { font-size: 1.25rem; font-weight: 800; margin-top: 4px; }
    .f-box .f-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }

    /* Clone detail cards */
    .clone-pills { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }
    .clone-pill {
      flex: 1 1 200px;
      padding: 10px 12px; border-radius: 10px;
      background: rgba(15, 23, 42, 0.72);
      border: 1px solid var(--border);
      cursor: pointer; transition: all 0.15s ease;
    }
    .clone-pill:hover { border-color: var(--accent); background: rgba(56, 189, 248, 0.08); }
    .clone-pill strong { font-size: 0.88rem; }
    .clone-pill .cp-meta { font-size: 0.76rem; color: var(--muted); margin-top: 3px; }
    .bar-track { height: 6px; border-radius: 99px; background: rgba(148,163,184,0.16); margin-top: 7px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 99px; }

    /* Tables */
    .table-scroll { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { color: var(--muted); font-weight: 600; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.4px; }
    tbody tr { transition: background 0.12s ease; }
    tbody tr:hover { background: rgba(56, 189, 248, 0.06); }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; white-space: nowrap; }
    .b-sens { background: rgba(52,211,153,0.16); color: var(--green); border: 1px solid rgba(52,211,153,0.3); }
    .b-res { background: rgba(251,113,133,0.16); color: var(--red); border: 1px solid rgba(251,113,133,0.3); }
    .b-lvl { background: rgba(56,189,248,0.15); color: var(--accent); border: 1px solid rgba(56,189,248,0.3); }
    .b-sig { background: rgba(129,140,248,0.16); color: #c7d2fe; border: 1px solid rgba(129,140,248,0.35); }

    /* Fishplot zoom */
    .fish-img { width: 100%; border-radius: 8px; background: #fff; cursor: zoom-in; border: 1px solid var(--border); transition: transform 0.18s ease; }
    .fish-img:hover { transform: scale(1.01); }

    /* Modal */
    #imgModal {
      display: none; position: fixed; inset: 0; z-index: 90;
      background: rgba(2, 6, 23, 0.88); backdrop-filter: blur(8px);
      align-items: center; justify-content: center; padding: 24px;
    }
    #imgModal.open { display: flex; }
    #imgModal img { max-width: 92vw; max-height: 88vh; border-radius: 10px; background: #fff; box-shadow: 0 20px 60px rgba(0,0,0,0.6); }

    .hidden-sec { display: none !important; }
    .btn-group { display: inline-flex; gap: 6px; flex-wrap: wrap; }
    /* --- Clonal Evolution sub-tabs -------------------------------------
       A separate class from .tab-btn on purpose: the top-level tab handler
       clears .active on every .tab-btn it finds, so reusing that class here
       would make the outer bar and this bar fight each other. */
    .subtabs {
      display: flex; flex-wrap: wrap; gap: 6px;
      padding: 5px; margin-bottom: 14px;
      background: rgba(10, 18, 34, 0.75);
      border: 1px solid var(--border);
      border-radius: 10px; width: fit-content;
    }
    .subtab-btn {
      background: transparent; color: var(--muted); border: none;
      padding: 7px 15px; border-radius: 7px; cursor: pointer;
      font-size: 0.82rem; font-weight: 600; letter-spacing: 0.01em;
      font-family: inherit; transition: background 0.15s, color 0.15s;
    }
    .subtab-btn:hover { color: var(--text); background: rgba(56, 189, 248, 0.08); }
    .subtab-btn.active { background: rgba(56, 189, 248, 0.16); color: var(--accent); }
    .subpanel[hidden] { display: none; }

    /* Placeholder containers before data arrives */
    .placeholder {
      display: flex; align-items: center; justify-content: center;
      min-height: 120px; border: 1px dashed var(--border);
      border-radius: 10px; color: var(--muted);
      font-size: 0.82rem; text-align: center; padding: 14px;
    }
    #cloneKpiStrip.placeholder { min-height: 86px; }
    #cloneBurdenChart.placeholder, #treeChart.placeholder { min-height: 260px; }

    /* Overview & Forecast: three horizontal KPI cards */
    .clone-kpi-strip {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 12px; margin-bottom: 4px;
    }
    .ck-card {
      display: flex; align-items: flex-start; gap: 12px;
      background: var(--card); border: 1px solid var(--border);
      border-left: 3px solid var(--accent);
      border-radius: 11px; padding: 13px 15px; min-height: 86px;
    }
    .ck-card.ck-good { border-left-color: var(--clone-sensitive); }
    .ck-card.ck-alert { border-left-color: var(--clone-resistant); }
    .ck-card.ck-info { border-left-color: var(--clone-trunk); }
    .ck-body { min-width: 0; }
    .ck-label {
      font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.07em;
      color: var(--muted); font-weight: 700;
    }
    .ck-val { font-size: 1.42rem; font-weight: 700; margin-top: 3px; line-height: 1.15; }
    .ck-val.small { font-size: 1.02rem; word-break: break-word; }
    .ck-sub { font-size: 0.75rem; color: var(--muted); margin-top: 4px; line-height: 1.45; }
    .ck-sub b { color: var(--text); font-weight: 600; }

    /* Shared clone colour legend, shown in both sub-tabs */
    .clone-legend {
      display: flex; flex-wrap: wrap; gap: 14px;
      margin: 10px 0 2px; font-size: 0.78rem; color: var(--muted);
    }
    .clone-legend span { display: inline-flex; align-items: center; gap: 6px; }
    .clone-legend i {
      width: 11px; height: 11px; border-radius: 3px; display: inline-block;
    }
    .lg-trunk { background: var(--clone-trunk); }
    .lg-sens { background: var(--clone-sensitive); }
    .lg-res { background: var(--clone-resistant); }
  </style>
</head>
<body>

<!-- ======================================================================= -->
<!-- HERO. Purely presentational: it drives the existing controls in the     -->
<!-- workspace header below rather than calling any endpoint of its own.     -->
<!-- ======================================================================= -->
<section id="hero">
  <canvas id="heroCanvas" aria-hidden="true"></canvas>

  <nav class="hero-nav">
    <div class="hero-wordmark reveal r1">OncoEvoAI</div>
    <div class="nav-pill reveal r1">
      <a href="#sec-overview" data-jump="all">Overview</a>
      <a href="#sec-sigs" data-jump="sigs">Signatures</a>
      <a href="#sec-ppi" data-jump="ppi">Pathways</a>
      <a href="#sec-board" data-jump="board">Evidence</a>
      <a href="#sec-clones" data-jump="clones">Clonal Forecast</a>
    </div>
    <button class="nav-cta reveal r1" id="heroLaunch">Analyze Sample &rarr;</button>
  </nav>

  <div class="hero-editorial">
    <h1 class="hero-headline reveal r2">
      Precision oncology,<br />
      made <em>readable</em> before relapse starts.
    </h1>
    <p class="hero-sub reveal r3">
      Turn one tumour mutation file into the pathways it damages, the drug evidence
      that already exists, and the resistant clone that has not surfaced yet.
    </p>
    <div class="hero-actions reveal r4">
      <button class="hero-primary" id="heroUpload">Upload .MAF Sample &rarr;</button>
    </div>
  </div>

  <div class="stage-strip reveal r5">
    <button class="stage-step" data-jump="all"><span class="stage-dot"></span>Upload MAF</button>
    <span class="stage-rule"></span>
    <button class="stage-step" data-jump="sigs"><span class="stage-dot"></span>Signatures</button>
    <span class="stage-rule"></span>
    <button class="stage-step" data-jump="ppi"><span class="stage-dot"></span>Pathways &amp; Hubs</button>
    <span class="stage-rule"></span>
    <button class="stage-step" data-jump="board"><span class="stage-dot"></span>Clinical Evidence</button>
    <span class="stage-rule"></span>
    <button class="stage-step" data-jump="clones"><span class="stage-dot"></span>Clonal Rotation</button>
  </div>
</section>

<div id="workspace"><span id="sec-overview"></span>
  <header>
    <div class="brand">
      <div class="brand-dot"></div>
      <h1>Clinical Oncology &amp; Clonal Intelligence</h1>
    </div>
    <div class="controls">
      <select id="sampleSelect"></select>
      <button id="runSampleBtn">Analyze Sample</button>
      <input type="file" id="fileUpload" accept=".maf,.vcf" />
      <button id="uploadBtn">Analyze File</button>
    </div>
  </header>

  <main>
    <div id="statusBar">
      <span class="pill-status"><span class="pulse" id="statusPulse"></span><span id="status">Loading cohort samples...</span></span>
      <span id="metaInfo" style="color:var(--muted);">100% Offline Local Engine</span>
    </div>

    <div class="tabs" id="tabBar">
      <button class="tab-btn active" data-tab="all">Overview</button>
      <button class="tab-btn" data-tab="sigs">Signatures &amp; Simulation</button>
      <button class="tab-btn" data-tab="clones">Clonal Evolution &amp; Fishplots</button>
      <button class="tab-btn" data-tab="ppi">PPI Network &amp; Pathways</button>
      <button class="tab-btn" data-tab="board">Tumor Board Table</button>
      <a class="nav-jump" href="#soapSection" id="soapJump">&#9662; SOAP Note</a>
    </div>

    <!-- KPI Row -->
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Active Sample</div><div class="val" id="kSample" style="font-size:0.98rem;word-break:break-word;">-</div><div class="sub" id="kGenes">- unique genes</div></div>
      <div class="kpi"><div class="label">Total Mutations</div><div class="val" id="kMuts">-</div><div class="sub">Parsed variants</div></div>
      <div class="kpi"><div class="label">SBS96 Cosine Fit</div><div class="val" id="kCos">-</div><div class="sub" id="kCosNote">COSMIC v3.4 NNLS</div></div>
      <div class="kpi kpi-amber"><div class="label">Detected Clones</div><div class="val" id="kClones">-</div><div class="sub" id="kShannon">Shannon H = -</div></div>
      <div class="kpi kpi-green"><div class="label">Rotation Burden Drop</div><div class="val" id="kDrop" style="color:var(--green)">-</div><div class="sub" id="kDelay">Relapse delay: -</div></div>
      <div class="kpi"><div class="label">CIViC Actionable</div><div class="val" id="kCivic">-</div><div class="sub" id="kSigCount">- sig rules</div></div>
      <div class="kpi" id="kBaselineCard"><div class="label">vs Top-10 Hotspot Baseline</div><div class="val" id="kBaseline" style="font-size:1.15rem;">-</div><div class="sub" id="kBaselineSub">Naive canonical-gene panel</div></div>
    </div>

    <!-- Signatures + Therapy Simulation -->
    <div class="grid-2 sec-block" id="sec-sigs" data-sec="sigs">
      <div class="card">
        <div class="card-head">
          <h2><span class="tag">01</span>COSMIC v3.4 SBS96 Mutational Signatures</h2>
          <span class="badge b-sig" id="domSigBadge">-</span>
        </div>
        <div id="sigChart" class="chart"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <h2><span class="tag">02</span>Clonal Therapy Simulation</h2>
          <div class="btn-group">
            <button class="ghost active" data-sim="both">Compare Both</button>
            <button class="ghost" data-sim="mono">Monotherapy</button>
            <button class="ghost" data-sim="rot">Drug Rotation</button>
          </div>
        </div>
        <div id="simChart" class="chart"></div>
      </div>
    </div>

    <!-- Clonal Evolution: Overview & Forecast | Detailed Fishplot -->
    <div class="card sec-block" id="sec-clones" data-sec="clones" style="margin-bottom:16px;">
      <div class="card-head">
        <h2><span class="tag">03</span>Clonal Evolution &amp; Resistance Forecast</h2>
        <span style="font-size:0.78rem;color:var(--muted);">Trunk &rarr; branch lineages, therapy burden and relapse outlook</span>
      </div>

      <div class="subtabs" id="cloneTabBar" role="tablist">
        <button class="subtab-btn active" data-clonetab="overview" role="tab" aria-selected="true" aria-controls="cloneTabOverview">Overview &amp; Forecast</button>
        <button class="subtab-btn" data-clonetab="fish" role="tab" aria-selected="false" aria-controls="cloneTabFish">Detailed Fishplot</button>
      </div>

      <div class="clone-legend">
        <span><i class="lg-trunk"></i>Trunk clone (ID 0)</span>
        <span><i class="lg-sens"></i>Sensitive branch</span>
        <span><i class="lg-res"></i>Resistant branch</span>
      </div>

      <!-- Tab 1: Overview & Forecast (default active) -->
      <div class="subpanel" id="cloneTabOverview" data-clonepanel="overview" role="tabpanel">
        <!-- (1) KPI card strip -->
        <div id="cloneKpiStrip" class="placeholder">KPI strip — awaiting clonal simulation data</div>

        <!-- (2) Monotherapy vs Drug Rotation burden chart -->
        <h2 style="margin:18px 0 8px;font-size:0.95rem;"><span class="tag">03A</span>Monotherapy vs. Drug Rotation — Tumour Burden</h2>
        <div id="cloneBurdenChart" class="chart placeholder">Burden chart — awaiting clonal simulation data</div>

        <!-- (3) Trunk/Branch Resistance Forecast Tree -->
        <h2 style="margin:18px 0 8px;font-size:0.95rem;"><span class="tag">03B</span>Trunk &rarr; Branch Resistance Forecast Tree</h2>
        <div id="treeChart" class="chart-tree"></div>
        <div class="clone-pills" id="clonePills"></div>
        <div class="forecast-strip" id="forecastStrip"></div>
      </div>

      <!-- Tab 2: Detailed Fishplot — PyFish output, data computation unchanged -->
      <div class="subpanel" id="cloneTabFish" data-clonepanel="fish" role="tabpanel" hidden>
        <div class="grid-2">
          <div class="card">
            <div class="card-head">
              <h2><span class="tag">03C</span>PyFish Fishplot — Monotherapy</h2>
              <span class="badge b-res">Click image to zoom</span>
            </div>
            <img id="fishMono" class="fish-img" alt="Monotherapy Fishplot" />
          </div>
          <div class="card">
            <div class="card-head">
              <h2><span class="tag">03D</span>PyFish Fishplot — Drug Rotation</h2>
              <span class="badge b-sens">Click image to zoom</span>
            </div>
            <img id="fishRot" class="fish-img" alt="Rotation Fishplot" />
          </div>
        </div>
      </div>
    </div>

    <!-- PPI + Pathways -->
    <div class="grid-2 sec-block" id="sec-ppi" data-sec="ppi">
      <div class="card">
        <div class="card-head">
          <h2><span class="tag">04</span>STRING PPI Network &amp; Unmutated Hubs</h2>
          <span style="font-size:0.76rem;color:var(--muted);">Diamonds = unmutated hub targets</span>
        </div>
        <div id="netChart" class="chart"></div>
      </div>
      <div class="card">
        <div class="card-head"><h2><span class="tag">05</span>Enriched Reactome Pathways</h2></div>
        <div class="table-scroll" id="pathwayTableWrap"></div>
        <h2 style="margin:18px 0 10px;"><span class="tag">05B</span>Clonal Subpopulations Table</h2>
        <div class="table-scroll" id="cloneTableWrap"></div>
      </div>
    </div>

    <!-- Unified Oncology Dashboard Table -->
    <div class="card sec-block" id="sec-board" data-sec="board" style="margin-bottom:16px;">
      <div class="card-head">
        <h2><span class="tag">06</span>Unified Oncology Tumor Board Table</h2>
        <div class="controls">
          <input type="text" id="oncSearch" placeholder="Search gene, drug, pathway..." style="min-width:210px;" />
          <div class="btn-group" id="oncFilters">
            <button class="ghost active" data-filter="all">All</button>
            <button class="ghost" data-filter="sens">Sensitivity</button>
            <button class="ghost" data-filter="res">Resistance</button>
            <button class="ghost" data-filter="sig">Signatures</button>
          </div>
          <button class="ghost" id="exportCsvBtn">Export CSV</button>
        </div>
      </div>
      <div id="safetyBanner"></div>
      <div class="table-scroll" id="oncologyTableWrap"></div>
    </div>

    <!-- Detailed CIViC Table -->
    <div class="card sec-block" data-sec="board">
      <div class="card-head">
        <h2><span class="tag">07</span>Detailed CIViC Clinical Evidence &amp; Citations</h2>
      </div>
      <div class="table-scroll" id="evidenceTableWrap"></div>
    </div>

    <!-- Clinical SOAP Note. Deliberately not a .sec-block: it is its own
         section, outside the Clonal Evolution sub-tabs, and stays visible
         whichever top-level tab is selected. -->
    <div class="card" id="soapSection" style="margin-top:16px;">
      <div class="card-head">
        <h2><span class="tag">08</span>Grounded Clinical SOAP Note</h2>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <span class="soap-badge pending" id="soapModeBadge">Not generated</span>
          <span class="soap-badge pending" id="soapGroundBadge">Grounding &mdash;</span>
        </div>
      </div>
      <div class="soap-controls">
        <div class="soap-ctx">
          <label for="soapContext">Patient context (Subjective) &mdash; optional</label>
          <textarea id="soapContext" rows="2"
            placeholder="e.g. 58F, adrenocortical carcinoma, post right adrenalectomy; rising cortisol on follow-up."></textarea>
        </div>
        <div class="soap-actions">
          <div class="soap-engine">
            <label for="soapEngine">Engine</label>
            <select id="soapEngine">
              <option value="deterministic" selected>Deterministic Offline</option>
              <option value="ollama">Ollama (Local Server)</option>
              <option value="medgemma">MedGemma (In-Process + Verifier)</option>
            </select>
          </div>
          <button id="soapGenBtn">Generate SOAP Note</button>
          <button id="soapDownloadBtn" disabled style="opacity:0.5;">Download SOAP (.md)</button>
        </div>
      </div>
      <div class="soap-note" id="soapNote">
        <p style="color:#94a3b8;margin:0;">Analyse a sample, then generate a SOAP note grounded
        entirely in this run's computed values. Works fully offline; the local LLM is an optional
        rewriting step that may never introduce a drug, score or citation of its own.</p>
      </div>
      <div class="soap-meta" id="soapMeta"></div>
      <div class="soap-meta" style="margin-top:6px;opacity:0.85;">
        Research-use-only decision-support summary &mdash; verify with clinical team.
      </div>
    </div>

    <!-- Longitudinal comparison. Like the SOAP card this is not a .sec-block,
         so it stays available on every tab and never touches the Clonal
         Evolution sub-tabs. Collapsed by default to keep the page compact. -->
    <details class="card" id="compareSection" style="margin-top:16px;">
      <summary>
        <h2 style="margin:0;"><span class="tag">09</span>Longitudinal Biopsy Comparison
          <span style="color:#94a3b8;font-weight:500;font-size:0.8rem;">(Baseline vs. Follow-up)</span></h2>
        <span class="chev"><span class="chev-icon">&#9660;</span><span class="chev-text"></span></span>
      </summary>
      <div class="cmp-pickers">
        <div class="cmp-field">
          <label for="cmpBaseline">Baseline file (.maf / .vcf)</label>
          <input type="file" id="cmpBaseline" accept=".maf,.vcf" />
        </div>
        <div class="cmp-field">
          <label for="cmpFollowup">Follow-up file (.maf / .vcf)</label>
          <input type="file" id="cmpFollowup" accept=".maf,.vcf" />
        </div>
        <button id="cmpBtn">Compare Biopsies</button>
      </div>
      <div id="cmpStatus" class="cmp-note"></div>
      <div id="cmpResult"></div>
    </details>
  </main>
</div><!-- /#workspace -->


  <!-- ===================================================================== -->
  <!-- HERO ANIMATION MODULE                                                  -->
  <!-- Procedural canvas: halftone reaching hands + 3D DNA double helix.      -->
  <!-- No external assets, no network, no library. Self-contained IIFE.       -->
  <!-- ===================================================================== -->
  <script>
  (function () {
    "use strict";
    var canvas = document.getElementById("heroCanvas");
    var hero = document.getElementById("hero");
    if (!canvas || !hero) return;
    var ctx = canvas.getContext("2d");
    var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    var W = 0, H = 0, DPR = 1;
    var t0 = performance.now();
    var running = true, rafId = null;

    // Damped pointer parallax.
    var mx = 0, my = 0, px = 0, py = 0;

    // ---- Palette (kept in step with the CSS custom properties) ----
    var C_STRAND_A = [56, 189, 248];   // clinical cyan
    var C_STRAND_B = [59, 130, 246];   // clinical blue
    var C_RUNG     = [52, 211, 153];   // bio-emerald
    var C_ALERT    = [239, 68, 68];    // coral: the detected resistance mutation

    function rgba(c, a) { return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a + ")"; }
    function mix(a, b, t) {
      return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t].map(Math.round);
    }

    // ------------------------------------------------------------------ //
    // DNA double helix. Primitives are collected with their z, sorted, then
    // painted back to front so the front strand genuinely occludes the back.
    // ------------------------------------------------------------------ //
    var TURNS = 2.7, SAMPLES = 180, RUNG_EVERY = 5;
    var MARKED = 14;      // the nucleotide that flags as a mutation
    var FOCAL = 760;

    function drawHelix(cx, cy, elapsed, settle, scanPos) {
      var radius = Math.max(34, Math.min(W * 0.068, H * 0.10, 88));
      var height = Math.max(190, Math.min(H * 0.38, W * 0.26, 360));
      var rot = reduced ? 0.7 : elapsed * 0.00042;
      var prims = [];

      function node(k, strand) {
        var f = k / (SAMPLES - 1);
        var ang = f * Math.PI * 2 * TURNS + rot + (strand ? Math.PI : 0);
        var x = Math.sin(ang) * radius;
        var z = Math.cos(ang) * radius;
        var y = (f - 0.5) * height;
        var sc = FOCAL / (FOCAL - z);
        return { sx: cx + x * sc, sy: cy + y * sc, z: z, depth: (z + radius) / (2 * radius), sc: sc, f: f };
      }

      var A = [], B = [];
      for (var k = 0; k < SAMPLES; k++) { A.push(node(k, 0)); B.push(node(k, 1)); }

      // Backbone segments
      for (var s = 0; s < 2; s++) {
        var arr = s === 0 ? A : B;
        var base = s === 0 ? C_STRAND_A : C_STRAND_B;
        for (var i = 0; i < arr.length - 1; i++) {
          var p = arr[i], q = arr[i + 1];
          prims.push({ z: (p.z + q.z) / 2, kind: 0, p: p, q: q, col: base });
        }
      }
      // Base-pair rungs
      for (var r = 2; r < SAMPLES - 2; r += RUNG_EVERY) {
        prims.push({ z: (A[r].z + B[r].z) / 2, kind: 1, p: A[r], q: B[r], idx: r });
      }
      prims.sort(function (a, b) { return a.z - b.z; });

      for (var n = 0; n < prims.length; n++) {
        var o = prims[n];
        if (o.kind === 0) {
          var dep = (o.p.depth + o.q.depth) / 2;
          // Front brighter and thicker; back faded into atmosphere.
          var lw = (1.1 + dep * 3.5) * settle;
          var al = (0.16 + dep * 0.80) * settle;
          ctx.beginPath();
          ctx.moveTo(o.p.sx, o.p.sy);
          ctx.lineTo(o.q.sx, o.q.sy);
          ctx.lineCap = "round";
          // Glow as a wider, fainter stroke underneath rather than shadowBlur:
          // visually equivalent here and far cheaper per frame.
          if (dep > 0.68) {
            ctx.strokeStyle = rgba(o.col, 0.13 * settle);
            ctx.lineWidth = lw * 3.2;
            ctx.stroke();
          }
          ctx.strokeStyle = rgba(o.col, al);
          ctx.lineWidth = lw;
          ctx.stroke();
        } else {
          var dp = (o.p.depth + o.q.depth) / 2;
          // Scan wave: a travelling band that brightens the rungs it crosses.
          var yMid = (o.p.sy + o.q.sy) / 2;
          var band = scanPos === null ? 0 : Math.max(0, 1 - Math.abs(yMid - scanPos) / 64);
          var marked = (o.idx === MARKED);
          var col = marked ? mix(C_ALERT, [255, 255, 255], band * 0.45)
                           : mix(C_RUNG, [255, 255, 255], band * 0.5);
          var al2 = (0.10 + dp * 0.56 + band * 0.42 + (marked ? 0.16 : 0)) * settle;
          ctx.beginPath();
          ctx.moveTo(o.p.sx, o.p.sy);
          ctx.lineTo(o.q.sx, o.q.sy);
          ctx.strokeStyle = rgba(col, Math.min(1, al2));
          ctx.lineWidth = (0.9 + dp * 1.9 + band * 1.1) * settle;
          ctx.lineCap = "round";
          ctx.stroke();
          // Nucleotide nodes
          for (var e = 0; e < 2; e++) {
            var pt = e === 0 ? o.p : o.q;
            var rr = (1.5 + pt.depth * 2.9 + band * 1.5 + (marked ? 0.9 : 0)) * settle;
            ctx.beginPath();
            ctx.arc(pt.sx, pt.sy, rr, 0, Math.PI * 2);
            ctx.fillStyle = rgba(col, Math.min(1, (0.22 + pt.depth * 0.74 + band * 0.3) * settle));
            ctx.fill();
            // Halo as a second faint disc rather than a blur filter.
            if (pt.depth > 0.78 || band > 0.4 || marked) {
              ctx.beginPath();
              ctx.arc(pt.sx, pt.sy, rr * 1.95, 0, Math.PI * 2);
              ctx.fillStyle = rgba(col, (0.07 + band * 0.09) * settle);
              ctx.fill();
            }
          }
        }
      }
      return { radius: radius, height: height };
    }

    // ---------------------------- resize ---------------------------- //
    function resize() {
      DPR = Math.min(window.devicePixelRatio || 1, 2);
      W = hero.clientWidth; H = hero.clientHeight;
      canvas.width = Math.round(W * DPR);
      canvas.height = Math.round(H * DPR);
      canvas.style.width = W + "px";
      canvas.style.height = H + "px";
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    }

    // ---------------------------- frame ----------------------------- //
    function easeOut(x) { return 1 - Math.pow(1 - x, 3); }

    function frame(now) {
      var elapsed = now - t0;
      ctx.clearRect(0, 0, W, H);

      // Load choreography: bloom, then helix, then hands glide inward.
      var tBloom  = reduced ? 1 : Math.min(1, elapsed / 560);
      var tHelix  = reduced ? 1 : Math.min(1, Math.max(0, (elapsed - 240) / 860));

      var cx = W / 2, cy = H * 0.60;
      var helixReach = Math.max(190, Math.min(H * 0.38, W * 0.26, 360)) * 0.62;

      // 1. radial bloom
      var bg = ctx.createRadialGradient(cx, cy, 0, cx, cy, Math.max(W, H) * 0.42);
      bg.addColorStop(0, "rgba(59,130,246," + (0.19 * tBloom) + ")");
      bg.addColorStop(0.40, "rgba(30,64,120," + (0.08 * tBloom) + ")");
      bg.addColorStop(1, "rgba(5,6,8,0)");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      // 2. the helix is the only subject: it settles upward into rotation
      var glide = (1 - easeOut(tHelix)) * 38;
      var scanPos = null;
      if (!reduced && tHelix > 0.85) {
        var period = 5400;
        var ph = (elapsed % period) / period;
        if (ph < 0.60) scanPos = (cy - helixReach) + ph / 0.60 * (helixReach * 2);
      }
      ctx.save();
      ctx.translate(px * 7, -py * 7);
      drawHelix(cx, cy + glide, elapsed, easeOut(tHelix), scanPos);
      ctx.restore();

      // damped pointer follow
      px += (mx - px) * 0.045;
      py += (my - py) * 0.045;

      if (reduced) return;                 // one crisp static frame
      if (running) rafId = requestAnimationFrame(frame);
    }

    // ---------------------------- wiring ---------------------------- //
    window.addEventListener("resize", function () { resize(); if (reduced) requestAnimationFrame(frame); });
    hero.addEventListener("mousemove", function (e) {
      var b = hero.getBoundingClientRect();
      mx = ((e.clientX - b.left) / b.width - 0.5) * 2;
      my = ((e.clientY - b.top) / b.height - 0.5) * 2;
    });
    hero.addEventListener("mouseleave", function () { mx = 0; my = 0; });

    // Stop drawing once the clinician has scrolled into the workspace.
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        var vis = entries[0].isIntersecting;
        if (vis && !running && !reduced) {
          running = true; t0 = performance.now() - 3000; rafId = requestAnimationFrame(frame);
        } else if (!vis && running) {
          running = false;
          if (rafId) cancelAnimationFrame(rafId);
        }
      }, { threshold: 0.04 }).observe(hero);
    }

    resize();
    rafId = requestAnimationFrame(frame);
    requestAnimationFrame(function () { hero.classList.add("hero-ready"); });

    // ---- Scroll-linked section reveals ----
    if ("IntersectionObserver" in window && !reduced) {
      var secs = document.querySelectorAll("#workspace .card, #workspace .grid-2, #workspace .kpi-grid");
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) {
          if (e.isIntersecting) { e.target.classList.add("ws-in"); io.unobserve(e.target); }
        });
      }, { threshold: 0.06, rootMargin: "0px 0px -40px 0px" });
      secs.forEach(function (el) { el.classList.add("ws-reveal"); io.observe(el); });
    }

    // ---- Plotly theme ---------------------------------------------------
    // Registered as the default template so every existing chart adopts the
    // clinical palette, transparent surface and tabular figures without any
    // render function being touched.
    if (window.Plotly && Plotly.templates) {
      var line = "rgba(255,255,255,0.07)";
      Plotly.templates.oncoevo = {
        layout: {
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "rgba(0,0,0,0)",
          font: {
            family: getComputedStyle(document.documentElement).getPropertyValue("--font-sans").trim()
                    || "Inter, system-ui, sans-serif",
            color: "#9aa4b2", size: 11.5
          },
          colorway: ["#3b82f6", "#10b981", "#ef4444", "#38bdf8", "#f59e0b", "#a78bfa"],
          xaxis: { gridcolor: line, zerolinecolor: line, linecolor: line,
                   tickfont: { color: "#9aa4b2" }, title: { font: { color: "#9aa4b2" } } },
          yaxis: { gridcolor: line, zerolinecolor: line, linecolor: line,
                   tickfont: { color: "#9aa4b2" }, title: { font: { color: "#9aa4b2" } } },
          hoverlabel: {
            bgcolor: "rgba(12,17,25,0.96)", bordercolor: "rgba(255,255,255,0.12)",
            font: { color: "#f5f7fa", size: 12 }
          },
          legend: { font: { color: "#9aa4b2" }, bgcolor: "rgba(0,0,0,0)" },
          margin: { t: 34, r: 18, b: 44, l: 56 }
        }
      };
      Plotly.templates.default = "oncoevo";
    }

    // ---- Hero controls drive the existing workspace widgets ---- //
    function go(sel) {
      var el = document.querySelector(sel);
      if (el) el.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
    }
    function activateTab(tab) {
      var btn = document.querySelector('.tab-btn[data-tab="' + tab + '"]');
      if (btn) btn.click();
    }
    document.querySelectorAll("[data-jump]").forEach(function (el) {
      el.addEventListener("click", function (ev) {
        ev.preventDefault();
        var tab = el.getAttribute("data-jump");
        activateTab(tab);
        go(tab === "all" ? "#workspace" : "#sec-" + tab);
      });
    });
    var launch = document.getElementById("heroLaunch");
    if (launch) launch.addEventListener("click", function () { go("#workspace"); });
    var up = document.getElementById("heroUpload");
    if (up) up.addEventListener("click", function () {
      go("#workspace");
      var inp = document.getElementById("fileUpload");
      if (inp) setTimeout(function () { inp.click(); }, reduced ? 0 : 520);
    });
  })();
  </script>

  <div id="imgModal" onclick="this.classList.remove('open')">
    <img id="modalImg" src="" alt="Zoomed Fishplot" />
  </div>

  <script>
    let LAST_DATA = null;
    let SIM_MODE = "both";
    let ONC_FILTER = "all";

    // One shared clone palette for every tab. Read from the :root custom
    // properties so the CSS legend swatches and the Plotly traces cannot
    // drift apart -- there is a single place to change a clone colour.
    const cssVar = (name, fallback) => {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    };
    const CLONE_PALETTE = {
      trunk: cssVar("--clone-trunk", "#38bdf8"),       // Trunk clone, PyFish ID 0
      sensitive: cssVar("--clone-sensitive", "#34d399"),
      resistant: cssVar("--clone-resistant", "#fb7185"),
    };

    // Classify a clone into the palette. Index 0 is the trunk by the same
    // convention core/fishplot.py uses (PyFish Id 0 is the ancestral clone).
    function cloneRole(clone, index) {
      if (index === 0) return "trunk";
      const role = ((clone && clone.role) || "").toLowerCase();
      const vaf = clone && typeof clone.mean_vaf === "number" ? clone.mean_vaf : null;
      if (role.includes("resist") || role.includes("minor") || role.includes("latent")) return "resistant";
      if (vaf !== null && vaf < 0.15) return "resistant";
      return "sensitive";
    }
    const cloneColor = (clone, index) => CLONE_PALETTE[cloneRole(clone, index)];

    // A Plotly chart drawn inside a hidden container has no width, so it must
    // be resized once its panel becomes visible. responsive:true only reacts
    // to window resize, which is not what a tab switch is.
    function resizePlots(root) {
      const scope = root || document;
      scope.querySelectorAll(".js-plotly-plot").forEach(el => {
        if (el.offsetParent !== null) {
          try { Plotly.Plots.resize(el); } catch (e) { /* not yet plotted */ }
        }
      });
    }

    const plotBase = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#e2e8f0", size: 12, family: "Inter, Segoe UI, system-ui, sans-serif" },
      margin: { t: 22, r: 22, b: 44, l: 56 },
    };

    function setStatus(msg, busy = false) {
      document.getElementById("status").textContent = msg;
      document.getElementById("statusPulse").style.background = busy ? "#fbbf24" : "#34d399";
    }

    function renderSimChart(data) {
      const container = document.getElementById("simChart");
      if (!data.simulation || !data.simulation.monotherapy) {
        container.innerHTML = "<p style='color:#94a3b8;padding:12px;'>Insufficient VAF data for therapy simulation.</p>";
        return;
      }
      const mono = data.simulation.monotherapy;
      const rot = data.simulation.rotation;
      const traces = [];
      if (SIM_MODE === "both" || SIM_MODE === "mono") {
        traces.push({
          x: mono.time_steps, y: mono.total_burden, mode: "lines",
          name: `Monotherapy (final ${mono.final_burden})`,
          line: { color: "#fb7185", width: 3 },
          fill: SIM_MODE === "mono" ? "tozeroy" : "none",
          fillcolor: "rgba(251,113,133,0.12)"
        });
      }
      if (SIM_MODE === "both" || SIM_MODE === "rot") {
        traces.push({
          x: rot.time_steps, y: rot.total_burden, mode: "lines",
          name: `Drug Rotation (final ${rot.final_burden})`,
          line: { color: "#34d399", width: 3 },
          fill: SIM_MODE === "rot" ? "tozeroy" : "none",
          fillcolor: "rgba(52,211,153,0.12)"
        });
      }
      Plotly.newPlot(container, traces, {
        ...plotBase,
        xaxis: { title: "Therapy Time Step", gridcolor: "rgba(255,255,255,0.07)" },
        yaxis: { title: "Tumor Burden (0–1 Capacity)", range: [0, 1.05], gridcolor: "rgba(255,255,255,0.07)" },
        legend: { orientation: "h", y: 1.15 },
        shapes: [{
          type: "line", x0: 0, x1: 60, y0: 0.5, y1: 0.5,
          line: { color: "#fbbf24", width: 1.5, dash: "dot" }
        }],
        annotations: [{
          x: 59, y: 0.53, text: "Relapse threshold (0.50)", showarrow: false,
          xanchor: "right", font: { size: 10, color: "#fbbf24" }
        }]
      }, { responsive: true, displaylogo: false });
    }

    function renderClonalTree(data, highlightId = null) {
      const clones = (data.clones && data.clones.clones) || [];
      const container = document.getElementById("treeChart");
      const pills = document.getElementById("clonePills");
      const strip = document.getElementById("forecastStrip");
      const simSum = (data.simulation && data.simulation.summary) || {};

      if (!clones.length) {
        container.innerHTML = "<p style='color:#94a3b8;padding:12px;'>No VAF data available for clonal tree reconstruction.</p>";
        pills.innerHTML = "";
        strip.innerHTML = "";
        return;
      }

      // Shared palette: blue trunk, green sensitive branch, red resistant branch
      const colorFor = (c, i) => cloneColor(c, i);

      // Node geometry comes from tree_payload (core/clones.py): depth is walked
      // from the parent link and each column is evenly centred, so nothing here
      // assumes a clone count or a flat tree.
      const tree = data.clone_tree || {};
      const tnodes = tree.nodes || [];
      const nodes = clones.map((c, i) => ({ c: c, idx: i, color: colorFor(c, i) }));

      if (!tnodes.length) {
        container.innerHTML = "<p style='color:#94a3b8;padding:12px;'>Forecast tree unavailable for this sample.</p>";
      } else {
        const maxDepth = Math.max(1, tree.max_depth || 1);
        const colSizes = {};
        tnodes.forEach(n => { colSizes[n.depth] = Math.max(colSizes[n.depth] || 0, n.column_size || 1); });
        const widestCol = Math.max(...Object.values(colSizes));

        // Plot-space mapping. Padding leaves room for the column headers above
        // and the forecast labels below, so nothing is clipped.
        const X0 = 0.10, X1 = 0.90, Y0 = 0.16, Y1 = 0.86;
        const px = d => maxDepth === 0 ? X0 : X0 + (d / maxDepth) * (X1 - X0);
        const py = y => Y0 + y * (Y1 - Y0);

        // Markers shrink as a column fills up so they never overlap. Heights are
        // in pixels, so the budget is read from the container itself.
        const hpx = Math.max(220, container.clientHeight || 330);
        const slotPx = (hpx * (Y1 - Y0)) / widestCol;
        const capClone = Math.max(18, Math.min(58, slotPx - 16));
        const capFore = Math.max(14, Math.min(34, slotPx - 26));
        const fontSize = widestCol >= 5 ? 8 : (widestCol >= 4 ? 9 : 10);

        const posOf = {};
        tnodes.forEach(n => { posOf[n.id] = { x: px(n.depth), y: py(n.y), n: n }; });

        const cloneNodes = tnodes.filter(n => n.kind === "clone");
        const foreNodes = tnodes.filter(n => n.kind === "forecast");

        // --- edges -------------------------------------------------------
        const linX = [], linY = [];
        const riskX = [], riskY = [], supX = [], supY = [];
        (tree.edges || []).forEach(e => {
          const a = posOf[e.source], b2 = posOf[e.target];
          if (!a || !b2) return;
          if (e.kind === "lineage") { linX.push(a.x, b2.x, null); linY.push(a.y, b2.y, null); }
          else if ((b2.n.outcome || "") === "RELAPSE RISK") { riskX.push(a.x, b2.x, null); riskY.push(a.y, b2.y, null); }
          else { supX.push(a.x, b2.x, null); supY.push(a.y, b2.y, null); }
        });

        const traces = [];
        if (linX.length) traces.push({
          x: linX, y: linY, mode: "lines", hoverinfo: "none", showlegend: false,
          line: { color: "rgba(148,163,184,0.55)", width: 3 }
        });
        if (riskX.length) traces.push({
          x: riskX, y: riskY, mode: "lines", hoverinfo: "none", showlegend: false,
          line: { color: CLONE_PALETTE.resistant, width: 2, dash: "dot" }
        });
        if (supX.length) traces.push({
          x: supX, y: supY, mode: "lines", hoverinfo: "none", showlegend: false,
          line: { color: CLONE_PALETTE.sensitive, width: 2, dash: "dot" }
        });

        // --- observed clones: circles scaled by CCF ----------------------
        const roleColour = { "Trunk": CLONE_PALETTE.trunk, "Sensitive Branch": CLONE_PALETTE.sensitive,
                             "Resistant Branch": CLONE_PALETTE.resistant };
        traces.push({
          x: cloneNodes.map(n => posOf[n.id].x),
          y: cloneNodes.map(n => posOf[n.id].y),
          mode: "markers+text", type: "scatter",
          text: cloneNodes.map(n => `<b>${n.clone_id}</b>`),
          textposition: "middle center",
          textfont: { color: "#06101f", size: fontSize + 1, family: "Inter, Segoe UI, sans-serif" },
          hovertext: cloneNodes.map(n => {
            const genes = (n.mutated_genes || []).slice(0, 8).join(", ") || "none recorded";
            const vaf = n.vaf === null || n.vaf === undefined ? "n/a (latent)" : n.vaf;
            const ccf = n.ccf === null || n.ccf === undefined ? "n/a" : n.ccf;
            const ev = n.evidence_note ? `<br><br><i>${n.evidence_note}</i>` +
                       (n.evidence_ref ? `<br><span style="font-size:10px">${n.evidence_ref}</span>` : "")
                     : "<br><br><i>No matched CIViC resistance evidence.</i>";
            return `<b>${n.clone_id} — ${n.role}</b><br>` +
                   `VAF <b>${vaf}</b> &nbsp;•&nbsp; CCF <b>${ccf}</b><br>` +
                   `Monotherapy share <b>${n.monotherapy_final_share_pct}%</b><br>` +
                   `Rotation share <b>${n.rotation_final_share_pct}%</b><br>` +
                   `Genes: ${genes}${ev}`;
          }),
          hoverinfo: "text",
          marker: {
            symbol: "circle",
            // CCF drives the radius; a latent clone with no CCF gets the floor
            size: cloneNodes.map(n => {
              const ccf = (n.ccf === null || n.ccf === undefined) ? 0.25 : n.ccf;
              return Math.max(16, Math.min(capClone, 16 + ccf * 42));
            }),
            color: cloneNodes.map(n => roleColour[n.role] || CLONE_PALETTE.sensitive),
            opacity: cloneNodes.map(n => (!highlightId || highlightId === n.clone_id) ? 0.96 : 0.30),
            line: {
              color: cloneNodes.map(n => highlightId === n.clone_id ? "#ffffff" : "rgba(255,255,255,0.45)"),
              width: cloneNodes.map(n => highlightId === n.clone_id ? 3 : 1.6)
            }
          },
          showlegend: false
        });

        // --- forecast outcomes: diamonds scaled by monotherapy share -----
        if (foreNodes.length) traces.push({
          x: foreNodes.map(n => posOf[n.id].x),
          y: foreNodes.map(n => posOf[n.id].y),
          mode: "markers+text", type: "scatter",
          text: foreNodes.map(n =>
            `<b>${n.outcome}</b><br>Mono ${n.monotherapy_final_share_pct}% → Rot ${n.rotation_final_share_pct}%`),
          textposition: "bottom center",
          textfont: {
            size: fontSize,
            color: "#cbd5e1",
            family: "Inter, Segoe UI, sans-serif"
          },
          hovertext: foreNodes.map(n =>
            `<b>${n.clone_id} — ${n.outcome}</b><br>` +
            `Basis: ${n.basis}<br>` +
            `Monotherapy <b>${n.monotherapy_final_share_pct}%</b> → Rotation <b>${n.rotation_final_share_pct}%</b>`),
          hoverinfo: "text",
          marker: {
            symbol: "diamond",
            size: foreNodes.map(n => Math.max(12, Math.min(capFore, 12 + (n.monotherapy_final_share_pct / 100) * 24))),
            color: foreNodes.map(n => n.outcome === "RELAPSE RISK" ? CLONE_PALETTE.resistant : CLONE_PALETTE.sensitive),
            line: { color: "rgba(255,255,255,0.5)", width: 1.4 }
          },
          showlegend: false
        });

        // --- column headers ----------------------------------------------
        const depths = Object.keys(colSizes).map(Number).sort((a, b) => a - b);
        const headerFor = d => {
          if (d === 0) return "1. TRUNK";
          if (d === tree.max_depth) return "3. RESISTANCE FORECAST";
          return "2. BRANCH SUBCLONES";
        };
        const seen = {};
        const headers = depths.map(d => {
          const label = headerFor(d);
          if (seen[label]) return null;        // one header per column kind
          seen[label] = true;
          return {
            x: px(d), y: 0.985, xref: "x", yref: "y", text: label, showarrow: false,
            font: { size: 10, color: "#94a3b8", family: "Inter, Segoe UI, sans-serif" },
            xanchor: "center"
          };
        }).filter(Boolean);

        Plotly.newPlot(container, traces, {
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "rgba(15,23,42,0.45)",
          margin: { t: 10, r: 14, b: 10, l: 14 },
          xaxis: { range: [0, 1], visible: false, showgrid: false, zeroline: false, fixedrange: true },
          yaxis: { range: [0.02, 1.04], visible: false, showgrid: false, zeroline: false, fixedrange: true },
          hoverlabel: { bgcolor: "rgba(15,25,45,0.96)", bordercolor: "rgba(148,163,184,0.35)", align: "left" },
          annotations: headers
        }, { responsive: true, displaylogo: false, displayModeBar: false });
      }

      pills.innerHTML = nodes.map(n => {
        const genes = (n.c.representative_genes || []).slice(0, 4).join(", ") || "—";
        const activeBorder = highlightId === n.c.clone_id ? `style="border-color:${n.color};background:rgba(56,189,248,0.12);"` : "";
        return `<div class="clone-pill" data-cid="${n.c.clone_id}" ${activeBorder}>
          <strong style="color:${n.color}">${n.c.clone_id}: ${n.c.role}</strong>
          <div class="cp-meta">VAF ${n.c.mean_vaf} &bull; ${n.c.mutation_share_pct}% share &bull; ${genes}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, n.c.mutation_share_pct)}%;background:${n.color};"></div></div>
        </div>`;
      }).join("");

      pills.querySelectorAll(".clone-pill").forEach(el => {
        el.addEventListener("click", () => {
          const cid = el.getAttribute("data-cid");
          renderClonalTree(LAST_DATA, highlightId === cid ? null : cid);
        });
      });

      const monoRelapse = simSum.monotherapy_relapse_step != null ? `Step ${simSum.monotherapy_relapse_step}` : "None";
      const rotRelapse = simSum.rotation_relapse_step != null ? `Step ${simSum.rotation_relapse_step}` : "No Relapse";
      strip.innerHTML = `
        <div class="f-box mono">
          <div class="f-title">Continuous Monotherapy</div>
          <div class="f-val" style="color:var(--red)">${monoRelapse}</div>
          <div class="f-sub">Final burden: <strong>${simSum.monotherapy_final_burden ?? "-"}</strong> of capacity</div>
        </div>
        <div class="f-box rot">
          <div class="f-title">Alternating Drug Rotation</div>
          <div class="f-val" style="color:var(--green)">${rotRelapse}</div>
          <div class="f-sub">Final burden: <strong>${simSum.rotation_final_burden ?? "-"}</strong> of capacity</div>
        </div>
        <div class="f-box" style="border-left:3px solid var(--accent);">
          <div class="f-title">Estimated Benefit</div>
          <div class="f-val" style="color:var(--accent)">-${simSum.burden_reduction_pct ?? 0}%</div>
          <div class="f-sub">Burden reduction &bull; Delay: <strong>+${simSum.relapse_delay_steps ?? 0} steps</strong></div>
        </div>
      `;
    }

    // ---- Drug-Toxicity & Resistance Safety Checker ---------------------
    // Flags are computed server-side in core/safety.py + core/evidence.py; the
    // browser only colours them. Nothing is re-derived here.
    const SAFETY_STYLE = {
      CLEAR:                        { cls: "sf-clear",    text: "CLEAR" },
      CAUTION_SUBCLONAL_RESISTANCE: { cls: "sf-caution",  text: "CAUTION" },
      CONFLICT_RESISTANCE:          { cls: "sf-conflict", text: "CONFLICT" },
    };
    const escAttr = v => String(v == null ? "" : v)
      .replace(/&/g, "&amp;").replace(/"/g, "&quot;")
      .replace(/</g, "&lt;").replace(/>/g, "&gt;");

    function safetyBadge(row) {
      const flag = row && row.safety_flag;
      if (!flag) return "<span style='color:#64748b;'>&mdash;</span>";
      const st = SAFETY_STYLE[flag] || { cls: "sf-clear", text: flag };
      // title= gives the hover tooltip carrying the full safety_reason.
      return `<span class="sf-badge ${st.cls}" title="${escAttr(row.safety_reason || flag)}">${st.text}</span>`;
    }

    function renderSafetyBanner() {
      const el = document.getElementById("safetyBanner");
      const sf = LAST_DATA && LAST_DATA.safety;
      if (!sf) { el.innerHTML = ""; return; }
      const tone = sf.status === "CONFLICT_RESISTANCE" ? "conflict"
                 : sf.status === "CAUTION_SUBCLONAL_RESISTANCE" ? "caution"
                 : sf.status === "REVIEW_FLAGS" ? "caution" : "clear";
      const title = sf.status === "CLEAR" ? "No safety alerts" : "Safety &amp; conflict alerts";

      const conflictItems = (sf.resistance_conflicts || []).map(c =>
        `<li><strong>${escAttr(c.therapy)}</strong> &mdash; ${escAttr(c.safety_reason)}</li>`
      ).join("");
      const pgxItems = (sf.pgx_flags || []).map(f =>
        `<li><strong>${escAttr(f.gene)}</strong> (${escAttr(f.category)}; affects ${escAttr((f.agents || []).join(", "))}) &mdash; ${escAttr(f.caution)}</li>`
      ).join("");

      let body = `<div>${escAttr(sf.headline)}</div>`;
      if (conflictItems) body += `<ul>${conflictItems}</ul>`;
      if (pgxItems) {
        body += `<div style="margin-top:7px;font-weight:700;color:var(--amber);font-size:12px;">${escAttr(sf.pgx_label)}</div><ul>${pgxItems}</ul>`;
      }
      body += `<div class="sb-note">${escAttr(sf.disclaimer)}</div>`;
      el.innerHTML = `<div class="safety-banner ${tone}">
          <div class="sb-title">${title}</div>
          <div class="sb-body">${body}</div>
        </div>`;
    }

    function renderOncologyTable() {
      const wrap = document.getElementById("oncologyTableWrap");
      const raw = (LAST_DATA && LAST_DATA.evidence && LAST_DATA.evidence.oncology_table) || [];
      const q = (document.getElementById("oncSearch").value || "").trim().toLowerCase();

      const filtered = raw.filter(r => {
        const callU = (r.call || "").toUpperCase();
        const origU = (r.origin || "").toUpperCase();
        if (ONC_FILTER === "sens" && !(callU.includes("SENSITIVITY"))) return false;
        if (ONC_FILTER === "res" && !(callU.includes("RESISTANCE"))) return false;
        if (ONC_FILTER === "sig" && !(origU.includes("SIGNATURE"))) return false;
        if (q) {
          const hay = `${r.biomarker} ${r.origin} ${r.clone_context} ${r.pathway_or_etiology} ${r.predicted_therapy} ${r.call} ${r.evidence_ref}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      wrap.innerHTML = filtered.length
        ? `<table><thead><tr><th>Biomarker</th><th>Origin</th><th>Clone / Scope</th><th>Pathway / Etiology</th><th>Predicted Therapy</th><th>Call</th><th>Safety</th><th>Evidence / Ref</th></tr></thead><tbody>` +
          filtered.map(r => {
            const isRes = (r.call || "").toUpperCase().includes("RESISTANCE");
            const isSig = (r.origin || "").toUpperCase().includes("SIGNATURE");
            const badgeCls = isRes ? "b-res" : (isSig ? "b-sig" : "b-sens");
            return `<tr>
              <td><strong>${r.biomarker}</strong></td>
              <td>${r.origin}</td>
              <td>${r.clone_context}</td>
              <td>${r.pathway_or_etiology}</td>
              <td><strong>${r.predicted_therapy}</strong></td>
              <td><span class="badge ${badgeCls}">${r.call}</span></td>
              <td>${safetyBadge(r)}</td>
              <td style="color:#cbd5e1;font-size:0.78rem;">${r.evidence_ref}</td>
            </tr>`;
          }).join("") + `</tbody></table>`
        : "<p style='color:#94a3b8;padding:10px;'>No matching rows for the current filter.</p>";
    }

    // --- Overview & Forecast: KPI strip -----------------------------------
    function renderCloneKpis(data) {
      const el = document.getElementById("cloneKpiStrip");
      const k = data.rotation_kpis || {};
      if (!k.available) {
        el.className = "placeholder";
        el.innerHTML = "Insufficient VAF data for a clonal therapy simulation.";
        return;
      }
      el.className = "clone-kpi-strip";

      const fmt = v => (v === null || v === undefined) ? "-" : v;
      const red = k.burden_reduction_pct;
      const lo = k.lowest_vaf_resistant_branch;
      const sch = k.rotation_schedule || {};

      // 1. Burden reduction, rotation vs monotherapy
      const c1 = `
        <div class="ck-card ck-good">
          <div class="ck-body">
            <div class="ck-label">Burden Reduction</div>
            <div class="ck-val" style="color:var(--clone-sensitive)">${red === null || red === undefined ? "-" : red + "%"}</div>
            <div class="ck-sub">Rotation <b>${fmt(k.rotation_final_burden)}</b> vs monotherapy <b>${fmt(k.monotherapy_final_burden)}</b> at final step</div>
          </div>
        </div>`;

      // 2. Hidden resistant branch alert
      let c2;
      if (!lo) {
        c2 = `
        <div class="ck-card ck-info">
          <div class="ck-body">
            <div class="ck-label">Hidden Resistant Branch</div>
            <div class="ck-val small">None detected</div>
            <div class="ck-sub">No subclone expanded under monotherapy in this simulation.</div>
          </div>
        </div>`;
      } else {
        const vafTxt = (lo.baseline_vaf === null || lo.baseline_vaf === undefined)
          ? "latent (seeded, not observed)"
          : `starting VAF <b>${lo.baseline_vaf}</b>`;
        c2 = `
        <div class="ck-card ck-alert">
          <div class="ck-body">
            <div class="ck-label">Hidden Resistant Branch</div>
            <div class="ck-val small" style="color:var(--clone-resistant)">${lo.clone_id} &rarr; ${lo.monotherapy_final_share_pct}% under monotherapy</div>
            <div class="ck-sub">${lo.name} &bull; ${vafTxt} &bull; rotation holds it to <b>${lo.rotation_final_share_pct}%</b></div>
          </div>
        </div>`;
      }

      // 3. Optimal switch point, read from the simulated schedule
      const win = sch.windows || [];
      const drugs = (sch.drugs_used || []).join(" / ");
      const c3 = `
        <div class="ck-card ck-info">
          <div class="ck-body">
            <div class="ck-label">Optimal Switch Point</div>
            <div class="ck-val">${sch.switch_step === null || sch.switch_step === undefined ? "-" : "Step " + sch.switch_step}</div>
            <div class="ck-sub">${sch.cycle_length ? "Cycle length <b>" + sch.cycle_length + "</b> steps" : "No rotation cycle"} &bull; ${win.length} windows &bull; ${drugs || "-"}</div>
          </div>
        </div>`;

      el.innerHTML = c1 + c2 + c3;
    }

    // --- Overview & Forecast: monotherapy vs rotation burden --------------
    function renderBurdenChart(data) {
      const el = document.getElementById("cloneBurdenChart");
      const sim = data.simulation || {};
      if (!sim.monotherapy || !sim.rotation) {
        el.className = "chart placeholder";
        el.innerHTML = "Insufficient VAF data for a therapy burden comparison.";
        return;
      }
      el.className = "chart";
      el.innerHTML = "";

      const mono = sim.monotherapy, rot = sim.rotation;
      const sch = (data.rotation_kpis && data.rotation_kpis.rotation_schedule) || {};
      const windows = sch.windows || [];

      // Shade each rotation window behind the lines. Tints are assigned by the
      // drug's position in the schedule's own drug list, so no drug name or
      // time range is hardcoded here.
      const drugs = sch.drugs_used || [];
      const tints = ["rgba(56,189,248,0.10)", "rgba(129,140,248,0.13)",
                     "rgba(251,191,36,0.10)", "rgba(148,163,184,0.10)"];
      const shapes = windows.map(w => ({
        type: "rect", xref: "x", yref: "paper",
        x0: w.start_step - 0.5, x1: w.end_step + 0.5, y0: 0, y1: 1,
        fillcolor: tints[Math.max(0, drugs.indexOf(w.drug)) % tints.length],
        line: { width: 0 }, layer: "below"
      }));
      const annotations = windows.map(w => ({
        x: (w.start_step + w.end_step) / 2, y: 1.045,
        xref: "x", yref: "paper", text: w.drug, showarrow: false,
        font: { size: 9, color: "#94a3b8" }
      }));

      const traces = [
        {
          x: mono.time_steps, y: mono.total_burden, mode: "lines",
          name: "Monotherapy",
          line: { color: CLONE_PALETTE.resistant, width: 2.6, dash: "dash" },
          hovertemplate: "Monotherapy: %{y:.4f}<extra></extra>"
        },
        {
          x: rot.time_steps, y: rot.total_burden, mode: "lines",
          name: "Alternating Drug Rotation",
          line: { color: CLONE_PALETTE.sensitive, width: 3 },
          hovertemplate: "Rotation: %{y:.4f}<extra></extra>"
        }
      ];

      Plotly.newPlot(el, traces, {
        ...plotBase,
        margin: { t: 40, r: 22, b: 58, l: 72 },
        hovermode: "x unified",
        hoverlabel: { bgcolor: "rgba(15,25,45,0.95)", bordercolor: "rgba(148,163,184,0.3)" },
        // Plotly.js 4.x (bundled by plotly-python 7.x) ignores a plain string
        // axis title and silently falls back to its "Click to enter X axis
        // title" placeholder, which renders as nothing. The object form is
        // required for the title to appear at all.
        xaxis: {
          title: { text: "Simulation Time Step" },
          gridcolor: "rgba(255,255,255,0.07)", zeroline: false
        },
        yaxis: {
          title: { text: "Total Tumour Burden (0–1 capacity)" },
          range: [0, 1.05], gridcolor: "rgba(255,255,255,0.07)", zeroline: false
        },
        legend: { orientation: "h", y: 1.17, x: 0 },
        shapes: shapes,
        annotations: annotations
      }, { responsive: true, displaylogo: false });
    }

    function renderResult(data) {
      LAST_DATA = data;
      const simSum = (data.simulation && data.simulation.summary) || {};
      const directGenes = (data.evidence && data.evidence.actionable_mutated_genes) || [];
      const hubGenes = (data.evidence && data.evidence.actionable_hub_genes) || [];
      const sigRules = (data.evidence && data.evidence.actionable_signatures) || [];
      const clones = (data.clones && data.clones.clones) || [];
      const sigs = data.signatures.top_signatures || [];

      document.getElementById("kSample").textContent = data.sample_label;
      document.getElementById("kGenes").textContent = `${data.unique_genes ?? "-"} unique genes`;
      document.getElementById("kMuts").textContent = data.mutation_count;
      document.getElementById("kCos").textContent = data.signatures.cosine_similarity ?? "-";
      document.getElementById("kCosNote").textContent = (data.signatures.cosine_similarity >= 0.90) ? "Strong fit (>= 0.90)" : "COSMIC v3.4 NNLS";
      document.getElementById("kClones").textContent = data.clones.num_clones ?? 0;
      document.getElementById("kShannon").textContent = `Shannon H = ${data.clones.shannon_diversity ?? "-"}`;
      document.getElementById("kDrop").textContent = simSum.burden_reduction_pct != null ? `${simSum.burden_reduction_pct}%` : "-";
      document.getElementById("kDelay").textContent = `Relapse delay: +${simSum.relapse_delay_steps ?? 0} steps`;
      document.getElementById("kCivic").textContent = `${directGenes.length} / ${hubGenes.length}`;
      document.getElementById("kSigCount").textContent = `Direct / Hub • ${sigRules.length} sig rules`;
      document.getElementById("domSigBadge").textContent = sigs.length ? `Top: ${sigs[0].signature} (${sigs[0].contribution_pct}%)` : "No signature";

      // Head-to-head against the naive top-10 canonical hotspot panel, for THIS
      // patient. Values come from core/evidence.baseline_top10_comparison, which
      // eval/run_eval.py shares, so the card and the cohort benchmark agree.
      (function () {
        const bl = data.baseline_top10 || {};
        const card = document.getElementById("kBaselineCard");
        const val = document.getElementById("kBaseline");
        const sub = document.getElementById("kBaselineSub");
        card.classList.remove("kpi-green", "kpi-amber");
        const n = bl.pipeline_finding_count ?? 0;
        const matched = bl.baseline_genes_matched || [];
        const detail = `${bl.pipeline_direct_genes ?? 0} direct · ${bl.pipeline_hub_genes ?? 0} hub · ${bl.pipeline_signature_rules ?? 0} signature`;

        if (bl.verdict === "BASELINE_BLIND") {
          card.classList.add("kpi-green");
          val.innerHTML = `<span style="color:var(--green)">Baseline blind</span>`;
          sub.textContent = `0 of ${bl.baseline_panel_size ?? 10} canonical genes mutated — we find ${n} (${detail})`;
        } else if (bl.verdict === "BOTH_ACTIONABLE") {
          card.classList.add("kpi-amber");
          val.innerHTML = `<span style="color:var(--amber)">Both actionable</span>`;
          sub.textContent = `Baseline hits ${matched.join(", ")} — we find ${n} (${detail})`;
        } else if (bl.verdict === "BASELINE_ONLY") {
          card.classList.add("kpi-amber");
          val.innerHTML = `<span style="color:var(--amber)">Baseline only</span>`;
          sub.textContent = `Baseline hits ${matched.join(", ")} — pipeline found none`;
        } else {
          val.innerHTML = `<span style="color:var(--muted)">No signal</span>`;
          sub.textContent = `Neither the baseline nor the pipeline found an actionable signal`;
        }
      })();

      // 1. COSMIC Signatures Bar Chart
      Plotly.newPlot("sigChart", [{
        type: "bar",
        x: sigs.map(s => s.signature),
        y: sigs.map(s => s.contribution_pct),
        text: sigs.map(s => `${s.contribution_pct}%`),
        textposition: "outside",
        marker: {
          color: sigs.map((_, i) => i === 0 ? "#38bdf8" : (i === 1 ? "#818cf8" : "#64748b")),
          line: { color: "rgba(255,255,255,0.2)", width: 1 }
        }
      }], {
        ...plotBase,
        yaxis: { title: "Contribution (%)", gridcolor: "rgba(255,255,255,0.07)" },
        xaxis: { title: "COSMIC SBS Signature" }
      }, { responsive: true, displaylogo: false });

      // 2. Therapy Simulation
      renderSimChart(data);

      // 2b. Overview & Forecast tab: KPI strip + burden comparison
      renderCloneKpis(data);
      renderBurdenChart(data);

      // 3. Interactive Clonal Tree + Forecast Strip
      renderClonalTree(data, null);

      // 3A/3B. PyFish Fishplots
      const fp = data.fishplots || {};
      document.getElementById("fishMono").src = fp.monotherapy ? `data:image/png;base64,${fp.monotherapy}` : "";
      document.getElementById("fishRot").src = fp.rotation ? `data:image/png;base64,${fp.rotation}` : "";

      // 4. PPI Network Graph
      const net = data.network_layout || { nodes: [], edges: [] };
      if (net.nodes.length > 0) {
        const ex = [], ey = [];
        net.edges.forEach(e => { ex.push(e.x0, e.x1, null); ey.push(e.y0, e.y1, null); });
        const mutNodes = net.nodes.filter(n => n.role === "mutated");
        const hubNodes = net.nodes.filter(n => n.role === "hub");
        Plotly.newPlot("netChart", [
          { x: ex, y: ey, mode: "lines", line: { width: 0.9, color: "rgba(148,163,184,0.32)" }, hoverinfo: "none", showlegend: false },
          {
            x: mutNodes.map(n => n.x), y: mutNodes.map(n => n.y),
            text: mutNodes.map(n => `${n.id} (Mutated, deg=${n.degree})`),
            mode: "markers", name: "Mutated Genes",
            marker: { size: 9, color: "#38bdf8", opacity: 0.9 }, hoverinfo: "text"
          },
          {
            x: hubNodes.map(n => n.x), y: hubNodes.map(n => n.y),
            text: hubNodes.map(n => `${n.id} (Unmutated Hub, deg=${n.degree})`),
            mode: "markers+text", textposition: "top center", name: "PPI Hub Targets",
            marker: { size: 14, color: "#fbbf24", symbol: "diamond", line: { color: "#fff", width: 1 } },
            textfont: { size: 10, color: "#fde68a" }, hoverinfo: "text"
          }
        ], {
          ...plotBase,
          margin: { t: 10, r: 10, b: 10, l: 10 },
          xaxis: { visible: false }, yaxis: { visible: false },
          legend: { orientation: "h", y: 1.06 }
        }, { responsive: true, displaylogo: false });
      } else {
        document.getElementById("netChart").innerHTML = "<p style='color:#94a3b8;padding:12px;'>No high-confidence STRING PPI edges found for this sample.</p>";
      }

      // 5. Pathways Table
      const pws = (data.pathways.top_direct_pathways || []).slice(0, 6);
      document.getElementById("pathwayTableWrap").innerHTML = pws.length
        ? `<table><thead><tr><th>Reactome ID</th><th>Pathway</th><th>Hits</th><th>p-value</th></tr></thead><tbody>` +
          pws.map(p => `<tr><td><span class="badge b-lvl">${p.pathway_id}</span></td><td>${p.pathway_name}</td><td>${p.hit_count}/${p.pathway_size}</td><td>${p.p_value}</td></tr>`).join("") +
          `</tbody></table>`
        : "<p style='color:#94a3b8'>No enriched Reactome pathways.</p>";

      // 5B. Clones Table
      document.getElementById("cloneTableWrap").innerHTML = clones.length
        ? `<table><thead><tr><th>Clone</th><th>Role</th><th>Mean VAF</th><th>Share</th><th>Genes</th></tr></thead><tbody>` +
          clones.map(c => `<tr><td><strong>${c.clone_id}</strong></td><td>${c.role}</td><td>${c.mean_vaf}</td><td>${c.mutation_share_pct}%</td><td>${(c.representative_genes || []).slice(0,4).join(", ")}</td></tr>`).join("") +
          `</tbody></table>`
        : "<p style='color:#94a3b8'>No clonal clusters found.</p>";

      // 6. Unified Oncology Table (with search + filter)
      renderOncologyTable();
      renderSafetyBanner();

      // 7. Detailed CIViC Table
      const sens = (data.evidence.sensitivity_therapies || []).map(x => ({ ...x, _tag: "Sensitivity" }));
      const res = (data.evidence.resistance_alerts || []).map(x => ({ ...x, _tag: "Resistance" }));
      const allEv = [...sens, ...res].slice(0, 14);
      document.getElementById("evidenceTableWrap").innerHTML = allEv.length
        ? `<table><thead><tr><th>EID</th><th>Lvl</th><th>Gene / Origin</th><th>Profile</th><th>Therapies</th><th>Call</th><th>Citation</th></tr></thead><tbody>` +
          allEv.map(e => `<tr>
            <td>${e.evidence_id}</td>
            <td><span class="badge b-lvl">${e.evidence_level || "-"}</span></td>
            <td><strong>${e.gene}</strong><br><span style="color:#94a3b8;font-size:0.74rem">${e.target_origin}</span></td>
            <td>${e.molecular_profile}</td>
            <td>${e.therapies}</td>
            <td><span class="badge ${e._tag === "Sensitivity" ? "b-sens" : "b-res"}">${e.significance}</span></td>
            <td style="font-size:0.78rem;color:#cbd5e1;">${e.citation}</td>
          </tr>`).join("") + `</tbody></table>`
        : "<p style='color:#94a3b8'>No predictive therapy matches found in local CIViC database for this sample.</p>";
    }

    // Tabs
    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        const tab = btn.getAttribute("data-tab");
        document.querySelectorAll(".sec-block").forEach(sec => {
          sec.classList.toggle("hidden-sec", tab !== "all" && sec.getAttribute("data-sec") !== tab);
        });
        window.dispatchEvent(new Event("resize"));
        requestAnimationFrame(() => resizePlots());
      });
    });

    // Clonal Evolution sub-tabs. Scoped to #cloneTabBar and a distinct class
    // so the top-level .tab-btn handler above is left alone.
    document.querySelectorAll("#cloneTabBar .subtab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-clonetab");
        document.querySelectorAll("#cloneTabBar .subtab-btn").forEach(b => {
          const on = b === btn;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        document.querySelectorAll("[data-clonepanel]").forEach(panel => {
          panel.hidden = panel.getAttribute("data-clonepanel") !== target;
        });
        // The newly shown panel was zero-width a moment ago; resize after layout.
        requestAnimationFrame(() => resizePlots());
      });
    });

    // Simulation mode toggles
    document.querySelectorAll("[data-sim]").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-sim]").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        SIM_MODE = btn.getAttribute("data-sim");
        if (LAST_DATA) renderSimChart(LAST_DATA);
      });
    });

    // Oncology table filter + search + CSV export
    document.querySelectorAll("[data-filter]").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-filter]").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        ONC_FILTER = btn.getAttribute("data-filter");
        renderOncologyTable();
      });
    });
    document.getElementById("oncSearch").addEventListener("input", renderOncologyTable);

    document.getElementById("exportCsvBtn").addEventListener("click", () => {
      const rows = (LAST_DATA && LAST_DATA.evidence && LAST_DATA.evidence.oncology_table) || [];
      if (!rows.length) return;
      const cols = ["biomarker","origin","clone_context","pathway_or_etiology","predicted_therapy","call","evidence_ref"];
      const csv = [cols.join(",")].concat(
        rows.map(r => cols.map(c => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(","))
      ).join("\\n");
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `MED03_tumor_board_${(LAST_DATA.sample_label || "sample").replace(/[^a-zA-Z0-9_-]/g, "_")}.csv`;
      a.click();
    });

    // Fishplot click-to-zoom modal
    ["fishMono", "fishRot"].forEach(id => {
      document.getElementById(id).addEventListener("click", e => {
        if (!e.target.src) return;
        document.getElementById("modalImg").src = e.target.src;
        document.getElementById("imgModal").classList.add("open");
      });
    });

    async function loadSample(sampleId) {
      setStatus(`Running pipeline for ${sampleId}...`, true);
      const t0 = performance.now();
      const resp = await fetch(`/api/analyze/sample/${encodeURIComponent(sampleId)}`);
      if (!resp.ok) { setStatus(`Error: ${await resp.text()}`, false); return; }
      const data = await resp.json();
      renderResult(data);
      const ms = Math.round(performance.now() - t0);
      setStatus(`Ready — ${sampleId}`, false);
      document.getElementById("metaInfo").textContent = `100% Offline • End-to-end rendered in ${ms} ms`;
    }

    // ---- Clinical SOAP Note -------------------------------------------
    // The note is produced entirely server-side from this run's values; the
    // browser only renders it. No figure is computed or reformatted here.
    let SOAP_MD = null;

    // Minimal Markdown -> HTML. Escapes first, so nothing in the note can
    // inject markup even though the note is our own backend's output.
    function soapMarkdownToHtml(md) {
      const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
      const inline = s => esc(s)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\\*\\*([^*]+)\\*\\*/g, "<strong>$1</strong>")
        // Italics only at a word boundary, so underscores inside an
        // identifier (COSMIC_v3.4_SBS_GRCh38.txt) are left alone.
        .replace(/(^|[\\s(])_([^\\n]+?)_(?=[\\s).,;:]|$)/g, "$1<em>$2</em>");
      const out = [];
      let inList = false;
      const closeList = () => { if (inList) { out.push("</ul>"); inList = false; } };
      for (const raw of String(md).split("\\n")) {
        const line = raw.trimEnd();
        if (!line.trim()) { closeList(); continue; }
        if (line.startsWith("# ")) { closeList(); out.push(`<h3>${inline(line.slice(2))}</h3>`); }
        else if (line.startsWith("## ")) { closeList(); out.push(`<h3>${inline(line.slice(3))}</h3>`); }
        else if (line.startsWith("> ")) { closeList(); out.push(`<blockquote>${inline(line.slice(2))}</blockquote>`); }
        else if (line.startsWith("- ")) {
          if (!inList) { out.push("<ul>"); inList = true; }
          out.push(`<li>${inline(line.slice(2))}</li>`);
        } else { closeList(); out.push(`<p>${inline(line)}</p>`); }
      }
      closeList();
      return out.join("\\n");
    }

    const SOAP_MODES = {
      deterministic_offline:  { cls: "offline", text: "Deterministic Offline" },
      deterministic_fallback: { cls: "warn",    text: "Deterministic Fallback" },
      ollama_verified:        { cls: "llm",     text: "Ollama \u2014 Verified" },
      medgemma_verified:      { cls: "llm",     text: "MedGemma \u2014 Verified" },
    };

    function setSoapBadge(mode, modelName) {
      const badge = document.getElementById("soapModeBadge");
      const st = SOAP_MODES[mode];
      if (!st) {
        badge.className = "soap-badge pending";
        badge.textContent = "Not generated";
        return;
      }
      badge.className = "soap-badge " + st.cls;
      badge.textContent = st.text + (modelName && st.cls === "llm" ? " (" + modelName + ")" : "");
    }

    function setGroundBadge(check) {
      const badge = document.getElementById("soapGroundBadge");
      if (!check || !check.checked_count) {
        badge.className = "soap-badge pending";
        badge.textContent = "Grounding \u2014";
        badge.removeAttribute("title");
        return;
      }
      const pass = check.status === "PASS";
      badge.className = "soap-badge " + (pass ? "offline" : "warn");
      badge.textContent = (pass ? "PASS" : "FALLBACK_TRIGGERED") +
        " \u00b7 " + (check.checked_count - (check.missing_tokens || []).length) +
        "/" + check.checked_count + " facts";
      badge.title = pass
        ? "Every required fact appears verbatim in the generated note."
        : "Missing from the generated note: " + (check.missing_tokens || []).join(", ");
    }

    async function generateSoapNote() {
      const btn = document.getElementById("soapGenBtn");
      const noteEl = document.getElementById("soapNote");
      const metaEl = document.getElementById("soapMeta");
      const dlBtn = document.getElementById("soapDownloadBtn");
      if (!LAST_DATA) {
        noteEl.innerHTML = "<p style='color:#ef4444;margin:0;'>Analyse a sample or upload a file first.</p>";
        return;
      }
      const engine = document.getElementById("soapEngine").value;
      const label = { deterministic: "Generating\u2026", ollama: "Contacting Ollama\u2026",
                      medgemma: "Running MedGemma\u2026" }[engine] || "Generating\u2026";
      btn.disabled = true;
      btn.textContent = label;
      metaEl.textContent = "";
      try {
        const resp = await fetch("/api/soap", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sample_id: null,                       // reuse the cached last result
            patient_context: document.getElementById("soapContext").value || "",
            llm_backend: engine,
          }),
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({ detail: resp.statusText }));
          throw new Error(err.detail || `HTTP ${resp.status}`);
        }
        const data = await resp.json();
        SOAP_MD = data.markdown || "";
        noteEl.innerHTML = soapMarkdownToHtml(SOAP_MD);
        setSoapBadge(data.mode, data.model_name);
        setGroundBadge(data.grounding_check);
        dlBtn.disabled = false;
        dlBtn.style.opacity = "1";
        // Say plainly when a model was asked for but not used: serving the
        // offline note silently would misstate where the prose came from.
        if (data.fallback_reason) {
          metaEl.textContent = "Fell back to the deterministic note. " + data.fallback_reason;
        } else if (data.mode === "ollama_verified" || data.mode === "medgemma_verified") {
          metaEl.textContent = "Rewritten by " + (data.model_name || "the local model") +
            " and verified against " + (data.grounding_check || {}).checked_count +
            " required facts. Values were supplied, not generated.";
        } else {
          metaEl.textContent = "Deterministic offline note \u2014 every value read directly from this run's pipeline output.";
        }
      } catch (e) {
        noteEl.innerHTML = `<p style='color:#ef4444;margin:0;'>SOAP generation failed: ${escAttr(e.message || e)}</p>`;
        setSoapBadge(null); setGroundBadge(null);
      } finally {
        btn.disabled = false;
        btn.textContent = "Generate SOAP Note";
      }
    }

    document.getElementById("soapGenBtn").addEventListener("click", generateSoapNote);
    document.getElementById("soapDownloadBtn").addEventListener("click", () => {
      if (!SOAP_MD) return;
      const label = (LAST_DATA && LAST_DATA.sample_label ? LAST_DATA.sample_label : "sample")
        .replace(/[^A-Za-z0-9._-]+/g, "_");
      const blob = new Blob([SOAP_MD], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `SOAP_${label}.md`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    });

    // ---- Longitudinal Biopsy Comparison --------------------------------
    // Every number below is read from /api/compare; nothing is recomputed here.
    function cmpDeltaCard(label, baseVal, followVal, delta, opts) {
      const o = opts || {};
      // Direction is only meaningful when a delta exists. "up" is red because
      // for burden and clone count a rise is the adverse direction; charts that
      // invert that pass opts.invert.
      let tone = "flat";
      if (delta !== null && delta !== undefined && delta !== 0) {
        const rising = delta > 0;
        tone = (o.invert ? !rising : rising) ? "up" : "down";
      }
      const sign = (delta === null || delta === undefined) ? ""
                 : (delta > 0 ? "+" : "");
      const shown = (delta === null || delta === undefined) ? "n/a" : `${sign}${delta}`;
      const unit = o.unit || "";
      return `<div class="cmp-card ${tone}">
        <div class="cmp-label">${escAttr(label)}</div>
        <div class="cmp-val ${tone}">${escAttr(shown)}${escAttr(unit)}</div>
        <div class="cmp-sub">Baseline <strong>${escAttr(baseVal === null || baseVal === undefined ? "n/a" : baseVal)}</strong>
          &rarr; Follow-up <strong>${escAttr(followVal === null || followVal === undefined ? "n/a" : followVal)}</strong></div>
      </div>`;
    }

    function chips(list, max) {
      const arr = list || [];
      if (!arr.length) return "<span style='color:#64748b;font-size:12px;'>None</span>";
      const head = arr.slice(0, max).map(g => `<span class="cmp-chip">${escAttr(g)}</span>`).join("");
      const rest = arr.length > max ? `<span class="cmp-chip">+${arr.length - max} more</span>` : "";
      return head + rest;
    }

    function renderComparison(d) {
      const mb = d.mutation_burden || {};
      const gc = d.gene_changes || {};
      const ss = d.signature_shift || {};
      const cs = d.clonal_shift || {};
      const base = cs.baseline || {}, follow = cs.followup || {};

      const sigTone = ss.shifted ? "up" : "flat";
      const cards = [
        cmpDeltaCard("Total mutations", mb.baseline, mb.followup, mb.delta, {}),
        cmpDeltaCard("Unique genes", mb.baseline_unique_genes, mb.followup_unique_genes, mb.unique_genes_delta, {}),
        cmpDeltaCard("Clone count", base.num_clones, follow.num_clones, cs.num_clones_delta, {}),
        cmpDeltaCard("Shannon diversity", base.shannon_diversity, follow.shannon_diversity, cs.shannon_delta, {}),
        cmpDeltaCard("Top clone mean VAF", base.top_clone_mean_vaf, follow.top_clone_mean_vaf, cs.top_clone_vaf_delta, {}),
        `<div class="cmp-card ${sigTone}">
           <div class="cmp-label">Dominant signature</div>
           <div class="cmp-val ${sigTone}" style="font-size:1.15rem;">${escAttr(ss.label)}</div>
           <div class="cmp-sub">${ss.shifted ? "Dominant aetiology changed between biopsies."
             : "Same dominant signature in both biopsies."}</div>
         </div>`,
      ].join("");

      document.getElementById("cmpResult").innerHTML = `
        <div class="cmp-sub" style="margin-top:4px;">
          <strong>${escAttr(d.baseline_label)}</strong> &rarr; <strong>${escAttr(d.followup_label)}</strong>
        </div>
        <div class="cmp-grid">${cards}</div>
        <div class="cmp-genes">
          <div class="cmp-genebox gained">
            <h4>Newly gained genes (${gc.gained_count || 0})</h4>
            ${chips(gc.gained, 40)}
          </div>
          <div class="cmp-genebox cleared">
            <h4>No longer called (${gc.cleared_count || 0})</h4>
            ${chips(gc.cleared, 40)}
          </div>
        </div>
        <div class="cmp-note">Retained in both: <strong>${gc.retained_count || 0}</strong> genes.
          ${escAttr(d.caveat || "")}</div>`;
    }

    document.getElementById("cmpBtn").addEventListener("click", async () => {
      const btn = document.getElementById("cmpBtn");
      const status = document.getElementById("cmpStatus");
      const bf = document.getElementById("cmpBaseline").files[0];
      const ff = document.getElementById("cmpFollowup").files[0];
      if (!bf || !ff) {
        status.innerHTML = "<span style='color:#fb7185;'>Choose both a baseline and a follow-up file.</span>";
        return;
      }
      const form = new FormData();
      form.append("baseline", bf);
      form.append("followup", ff);
      btn.disabled = true;
      btn.textContent = "Comparing\u2026";
      status.textContent = "Running the full pipeline on both biopsies \u2014 this takes a while, since each file is analysed end to end.";
      document.getElementById("cmpResult").innerHTML = "";
      try {
        const resp = await fetch("/api/compare", { method: "POST", body: form });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({ detail: resp.statusText }));
          throw new Error(err.detail || `HTTP ${resp.status}`);
        }
        renderComparison(await resp.json());
        status.textContent = "";
      } catch (e) {
        status.innerHTML = `<span style='color:#fb7185;'>Comparison failed: ${escAttr(e.message || e)}</span>`;
      } finally {
        btn.disabled = false;
        btn.textContent = "Compare Biopsies";
      }
    });

    async function init() {
      const resp = await fetch("/api/samples");
      const payload = await resp.json();
      const sel = document.getElementById("sampleSelect");
      payload.samples.forEach(s => {
        const opt = document.createElement("option");
        opt.value = s.sample_id;
        opt.textContent = `${s.sample_id} (${s.mutation_count} muts)`;
        sel.appendChild(opt);
      });
      if (payload.samples.length > 0) {
        const ideal = payload.samples.find(s => s.mutation_count <= 150 && s.mutation_count >= 50) || payload.samples[0];
        sel.value = ideal.sample_id;
        await loadSample(ideal.sample_id);
      } else {
        setStatus("No cohort samples found. Upload a .maf or .vcf file to begin.", false);
      }
    }

    document.getElementById("runSampleBtn").addEventListener("click", () => {
      const sid = document.getElementById("sampleSelect").value;
      if (sid) loadSample(sid);
    });

    document.getElementById("uploadBtn").addEventListener("click", async () => {
      const fileInput = document.getElementById("fileUpload");
      if (!fileInput.files.length) { setStatus("Choose a .maf or .vcf file first.", false); return; }
      const form = new FormData();
      form.append("file", fileInput.files[0]);
      setStatus(`Analyzing uploaded file: ${fileInput.files[0].name}...`, true);
      const t0 = performance.now();
      const resp = await fetch("/api/analyze/upload", { method: "POST", body: form });
      if (!resp.ok) { setStatus(`Upload error: ${await resp.text()}`, false); return; }
      const data = await resp.json();
      renderResult(data);
      const ms = Math.round(performance.now() - t0);
      setStatus(`Ready — ${fileInput.files[0].name}`, false);
      document.getElementById("metaInfo").textContent = `100% Offline • Uploaded & rendered in ${ms} ms`;
    });

    init();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
