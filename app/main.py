from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
import tempfile

import networkx as nx
from fastapi import FastAPI, File, HTTPException, UploadFile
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
from core.clones import estimate_clones, simulate_therapy
from core.evidence import load_civic_tables, lookup_evidence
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

    mutated_set = {str(g).upper() for g in df["gene"].dropna().unique()}
    net_layout = _build_network_layout(mutated_set, path_res)

    return {
        "sample_label": label,
        "mutation_count": int(len(df)),
        "unique_genes": int(len(mutated_set)),
        "signatures": sig_res,
        "pathways": path_res,
        "network_layout": net_layout,
        "clones": clone_res,
        "simulation": sim_res,
        "fishplots": fishplots,
        "evidence": ev_res,
    }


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
    suffix = Path(file.filename or "upload.maf").suffix.lower()
    if suffix not in (".maf", ".txt", ".tsv", ".vcf"):
        raise HTTPException(status_code=400, detail="Upload a .maf, .txt, .tsv, or .vcf file.")

    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        df = parse_mutations(tmp_path)
        if df.empty:
            raise HTTPException(status_code=400, detail="No valid mutations parsed from uploaded file.")
        first_sid = df["sample_id"].iloc[0]
        if df["sample_id"].nunique() > 1:
            df = df[df["sample_id"] == first_sid]
        return _run_pipeline(df, f"{file.filename} ({first_sid})")
    finally:
        tmp_path.unlink(missing_ok=True)


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MED-03 | Clinical Oncology &amp; Clonal Intelligence</title>
  <script src="/plotly.min.js"></script>
  <style>
    :root {
      --bg: #070d1a;
      --surface: #0f192d;
      --card: rgba(18, 29, 51, 0.88);
      --card-hover: rgba(25, 39, 68, 0.96);
      --border: rgba(148, 163, 184, 0.16);
      --border-strong: rgba(56, 189, 248, 0.42);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --green: #34d399;
      --red: #fb7185;
      --amber: #fbbf24;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at 10% 0%, rgba(56, 189, 248, 0.14), transparent 36%),
        radial-gradient(circle at 90% 10%, rgba(129, 140, 248, 0.12), transparent 34%),
        radial-gradient(circle at 50% 100%, rgba(52, 211, 153, 0.08), transparent 40%),
        var(--bg);
      min-height: 100vh;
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
    .brand h1 { margin: 0; font-size: 1.15rem; font-weight: 700; letter-spacing: 0.2px; }
    .brand small { display: block; font-size: 0.72rem; color: var(--muted); font-weight: 500; margin-top: 1px; }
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
    .chart-tree { width: 100%; height: 245px; }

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
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-dot"></div>
      <div>
        <h1>MED-03 Clinical Oncology &amp; Clonal Intelligence</h1>
        <small>Offline COSMIC v3.4 &bull; STRING PPI &bull; Reactome &bull; Lotka-Volterra &bull; CIViC</small>
      </div>
    </div>
    <div class="controls">
      <select id="sampleSelect"></select>
      <button id="runSampleBtn">Analyze Sample</button>
      <input type="file" id="fileUpload" accept=".maf,.txt,.tsv,.vcf" />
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
    </div>

    <!-- KPI Row -->
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Active Sample</div><div class="val" id="kSample" style="font-size:0.98rem;word-break:break-word;">-</div><div class="sub" id="kGenes">- unique genes</div></div>
      <div class="kpi"><div class="label">Total Mutations</div><div class="val" id="kMuts">-</div><div class="sub">Parsed variants</div></div>
      <div class="kpi"><div class="label">SBS96 Cosine Fit</div><div class="val" id="kCos">-</div><div class="sub" id="kCosNote">COSMIC v3.4 NNLS</div></div>
      <div class="kpi kpi-amber"><div class="label">Detected Clones</div><div class="val" id="kClones">-</div><div class="sub" id="kShannon">Shannon H = -</div></div>
      <div class="kpi kpi-green"><div class="label">Rotation Burden Drop</div><div class="val" id="kDrop" style="color:var(--green)">-</div><div class="sub" id="kDelay">Relapse delay: -</div></div>
      <div class="kpi"><div class="label">CIViC Actionable</div><div class="val" id="kCivic">-</div><div class="sub" id="kSigCount">- sig rules</div></div>
    </div>

    <!-- Signatures + Therapy Simulation -->
    <div class="grid-2 sec-block" data-sec="sigs">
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

    <!-- Interactive Clonal Evolution Tree & Resistance Forecast -->
    <div class="card sec-block" data-sec="clones" style="margin-bottom:16px;">
      <div class="card-head">
        <h2><span class="tag">03</span>Interactive Clonal Trunk &rarr; Branch Tree &amp; Resistance Forecast</h2>
        <span style="font-size:0.78rem;color:var(--muted);">Hover nodes for genes &amp; VAF &bull; Click any clone card below to inspect</span>
      </div>
      <div id="treeChart" class="chart-tree"></div>
      <div class="clone-pills" id="clonePills"></div>
      <div class="forecast-strip" id="forecastStrip"></div>
    </div>

    <!-- PyFish Fishplots -->
    <div class="grid-2 sec-block" data-sec="clones">
      <div class="card">
        <div class="card-head">
          <h2><span class="tag">03A</span>PyFish Fishplot — Monotherapy</h2>
          <span class="badge b-res">Click image to zoom</span>
        </div>
        <img id="fishMono" class="fish-img" alt="Monotherapy Fishplot" />
      </div>
      <div class="card">
        <div class="card-head">
          <h2><span class="tag">03B</span>PyFish Fishplot — Drug Rotation</h2>
          <span class="badge b-sens">Click image to zoom</span>
        </div>
        <img id="fishRot" class="fish-img" alt="Rotation Fishplot" />
      </div>
    </div>

    <!-- PPI + Pathways -->
    <div class="grid-2 sec-block" data-sec="ppi">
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
    <div class="card sec-block" data-sec="board" style="margin-bottom:16px;">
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
      <div class="table-scroll" id="oncologyTableWrap"></div>
    </div>

    <!-- Detailed CIViC Table -->
    <div class="card sec-block" data-sec="board">
      <div class="card-head">
        <h2><span class="tag">07</span>Detailed CIViC Clinical Evidence &amp; Citations</h2>
      </div>
      <div class="table-scroll" id="evidenceTableWrap"></div>
    </div>
  </main>

  <div id="imgModal" onclick="this.classList.remove('open')">
    <img id="modalImg" src="" alt="Zoomed Fishplot" />
  </div>

  <script>
    let LAST_DATA = null;
    let SIM_MODE = "both";
    let ONC_FILTER = "all";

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
        xaxis: { title: "Therapy Time Step", gridcolor: "rgba(148,163,184,0.12)" },
        yaxis: { title: "Tumor Burden (0–1 Capacity)", range: [0, 1.05], gridcolor: "rgba(148,163,184,0.12)" },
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

      const colorFor = (c, i) => {
        if (i === 0) return "#38bdf8";
        if ((c.role || "").toLowerCase().includes("minor") || c.mean_vaf < 0.15) return "#fb7185";
        return "#fbbf24";
      };

      // Build branching tree coordinates (C1 trunk on left -> branches stacked cleanly)
      const nodes = [];
      const edgeX = [], edgeY = [];
      const trunk = clones[0];
      const tx = 0.15, ty = 0.5;
      nodes.push({ c: trunk, x: tx, y: ty, color: colorFor(trunk, 0), idx: 0 });

      const branches = clones.slice(1);
      branches.forEach((b, j) => {
        const bx = j === 0 ? 0.55 : 0.85;
        const spread = branches.length === 1 ? 0.5 : (0.78 - (j / (branches.length - 1)) * 0.56);
        const by = branches.length === 2 ? (j === 0 ? 0.68 : 0.30) : spread;
        const parentNode = j === 0 ? nodes[0] : nodes[1];
        edgeX.push(parentNode.x, bx, null);
        edgeY.push(parentNode.y, by, null);
        nodes.push({ c: b, x: bx, y: by, color: colorFor(b, j + 1), idx: j + 1 });
      });

      const sizes = nodes.map(n => Math.max(32, Math.min(72, 26 + n.c.mutation_share_pct * 0.65)));
      const hoverTexts = nodes.map(n =>
        `<b>${n.c.clone_id}: ${n.c.role}</b><br>` +
        `Mean VAF: <b>${n.c.mean_vaf}</b><br>` +
        `Mutation Share: <b>${n.c.mutation_share_pct}%</b><br>` +
        `Top Genes: ${(n.c.representative_genes || []).slice(0, 6).join(", ") || "N/A"}`
      );
      const labels = nodes.map(n => `<b>${n.c.clone_id}</b><br>VAF ${n.c.mean_vaf}<br>(${n.c.mutation_share_pct}%)`);

      Plotly.newPlot(container, [
        {
          x: edgeX, y: edgeY, mode: "lines",
          line: { color: "rgba(148,163,184,0.55)", width: 3 },
          hoverinfo: "none", showlegend: false
        },
        {
          x: nodes.map(n => n.x),
          y: nodes.map(n => n.y),
          mode: "markers+text",
          text: labels,
          textposition: "middle center",
          textfont: { color: "#06101f", size: 11, family: "Inter, Segoe UI, sans-serif" },
          hovertext: hoverTexts,
          hoverinfo: "text",
          marker: {
            size: sizes,
            color: nodes.map(n => n.color),
            opacity: nodes.map(n => (!highlightId || highlightId === n.c.clone_id) ? 0.96 : 0.35),
            line: {
              color: nodes.map(n => highlightId === n.c.clone_id ? "#ffffff" : "rgba(255,255,255,0.45)"),
              width: nodes.map(n => highlightId === n.c.clone_id ? 4 : 2)
            }
          },
          showlegend: false
        }
      ], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(15,23,42,0.45)",
        margin: { t: 18, r: 28, b: 18, l: 28 },
        xaxis: { range: [-0.02, 1.05], visible: false },
        yaxis: { range: [0.05, 0.95], visible: false },
        annotations: [
          { x: 0.15, y: 0.11, text: "Founding Trunk", showarrow: false, font: { size: 11, color: "#7dd3fc" } },
          ...(branches.length ? [{ x: 0.70, y: 0.11, text: "Evolving Branches & Resistance Pool", showarrow: false, font: { size: 11, color: "#fda4af" } }] : [])
        ]
      }, { responsive: true, displaylogo: false });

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
        ? `<table><thead><tr><th>Biomarker</th><th>Origin</th><th>Clone / Scope</th><th>Pathway / Etiology</th><th>Predicted Therapy</th><th>Call</th><th>Evidence / Ref</th></tr></thead><tbody>` +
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
              <td style="color:#cbd5e1;font-size:0.78rem;">${r.evidence_ref}</td>
            </tr>`;
          }).join("") + `</tbody></table>`
        : "<p style='color:#94a3b8;padding:10px;'>No matching rows for the current filter.</p>";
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
        yaxis: { title: "Contribution (%)", gridcolor: "rgba(148,163,184,0.12)" },
        xaxis: { title: "COSMIC SBS Signature" }
      }, { responsive: true, displaylogo: false });

      // 2. Therapy Simulation
      renderSimChart(data);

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
      if (!fileInput.files.length) { setStatus("Choose a .maf, .txt, or .vcf file first.", false); return; }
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
