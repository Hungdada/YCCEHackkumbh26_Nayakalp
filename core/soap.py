"""
Grounded Clinical SOAP Note Generator (MED-03 / OncoEvoAI).

Three selectable generation backends, all producing the same S/O/A/P structure:

  * ``deterministic`` - a Markdown template rendered straight from the pipeline
    result. Fully offline, no network, no optional dependency.
  * ``ollama``        - a local Ollama server used purely to rewrite the facts.
  * ``medgemma``      - a Hugging Face causal LM loaded in-process.

Both LLM backends are **rewriting steps only**. They receive a compact JSON of
facts already computed by the pipeline and are forbidden from introducing a
drug, gene, score or citation of their own. Their output is then checked by
``verify_soap_grounding``: if any required fact is missing from the generated
text, the result is discarded and the deterministic note is returned instead,
with the reason recorded in ``fallback_reason``.

That ordering matters. The deterministic note is always built first, so a model
that is slow, absent, or loose with the facts can never be the only thing
standing between the caller and a correct note.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT_SECONDS = 3.0
DEFAULT_OLLAMA_MODEL = "llama3.2"

DEFAULT_MEDGEMMA_MODEL = "google/medgemma-1.5-4b-it"
MEDGEMMA_MAX_NEW_TOKENS = 700

BACKENDS = ("deterministic", "ollama", "medgemma")

# Cached across calls so a 4B model is not re-loaded per request.
_MEDGEMMA_CACHE: dict = {"model": None, "tokenizer": None, "name": None, "device": None}

NO_CONTEXT_NOTE = (
    "No clinical history was entered for this analysis. The findings below are "
    "derived entirely from the submitted somatic variant file; they are not "
    "interpreted against symptoms, staging, prior therapy or comorbidity."
)

LLM_SYSTEM_RULES = (
    "You are formatting an oncology SOAP note. You will receive a JSON object of "
    "findings that were already computed. Rewrite them as clean clinical prose.\n"
    "ABSOLUTE RULES:\n"
    "1. Never introduce a drug, gene, signature, pathway, citation, evidence ID, "
    "percentage or score that is not present in the JSON.\n"
    "2. Never change a number. Copy every value exactly as written.\n"
    "3. Never state a diagnosis, prognosis or treatment decision. Describe only "
    "what the JSON reports.\n"
    "4. If a field is absent or empty, say the analysis did not produce it. Do "
    "not guess.\n"
    "5. Keep the five headings: Subjective, Objective, Assessment, Plan, "
    "Patient-Friendly Summary.\n"
)


# --------------------------------------------------------------------------- #
# small helpers - all of them fail soft, because a partial pipeline result
# (e.g. a tiny sample with no significant pathways) must still produce a note
# --------------------------------------------------------------------------- #
def _num(value, digits=2, suffix=""):
    """Format a number, or return 'not reported' when it is absent."""
    if value is None:
        return "not reported"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _pct(value, digits=2):
    return _num(value, digits, "%")


def _pval(value):
    if value is None:
        return "not reported"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v == 0.0:
        return "p < 1e-16"
    return f"p = {v:.3g}"


def _step(value):
    """Relapse steps are None when the threshold is never crossed; say so."""
    if value is None:
        return "none within the simulated horizon"
    return f"step {value}"


def _bullets(lines, empty="- None reported by this analysis."):
    lines = [l for l in lines if l]
    return "\n".join(lines) if lines else empty


# --------------------------------------------------------------------------- #
# structured extraction - the single source of truth for both modes
# --------------------------------------------------------------------------- #
def _extract(pipeline_result: dict, patient_context: str) -> dict:
    """Pull every value the note needs out of the pipeline result, verbatim."""
    pr = pipeline_result or {}
    sig = pr.get("signatures") or {}
    pw = pr.get("pathways") or {}
    clones = pr.get("clones") or {}
    sim = pr.get("simulation") or {}
    kpis = pr.get("rotation_kpis") or {}
    tree = pr.get("clone_tree") or {}
    ev = pr.get("evidence") or {}

    tree_nodes = tree.get("nodes") or []
    clone_nodes = [n for n in tree_nodes if n.get("kind") == "clone"]
    forecast_nodes = [n for n in tree_nodes if n.get("kind") == "forecast"]

    # Trunk is the depth-0 clone (PyFish Id 0). Its identifier and display name
    # come from core/clones.py; nothing here assumes "C1".
    trunk = next((n for n in clone_nodes if n.get("depth") == 0), None)
    branches = [n for n in clone_nodes if n.get("depth", 0) > 0]

    low_vaf = kpis.get("lowest_vaf_resistant_branch") or {}
    schedule = kpis.get("rotation_schedule") or {}
    summary = sim.get("summary") or {}

    onc_rows = ev.get("oncology_table") or []
    sensitivity_rows = [r for r in onc_rows if not str(r.get("call", "")).upper().startswith("RESISTANCE")]
    resistance_rows = [r for r in onc_rows if str(r.get("call", "")).upper().startswith("RESISTANCE")]

    return {
        "sample_label": pr.get("sample_label"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "patient_context": (patient_context or "").strip(),
        "objective": {
            "mutation_count": pr.get("mutation_count"),
            "unique_genes": pr.get("unique_genes"),
            "snvs_with_context": sig.get("total_snvs_with_context"),
            "sbs96_cosine_similarity": sig.get("cosine_similarity"),
            "cosmic_reference": sig.get("source"),
            "top_signatures": [
                {
                    "signature": s.get("signature"),
                    "contribution_pct": s.get("contribution_pct"),
                    "estimated_mutations": s.get("estimated_mutations"),
                }
                for s in (sig.get("top_signatures") or [])[:5]
            ],
            "signature_warning": sig.get("warning"),
            "top_pathways": [
                {
                    "pathway_name": p.get("pathway_name"),
                    "pathway_id": p.get("pathway_id"),
                    "hit_count": p.get("hit_count"),
                    "pathway_size": p.get("pathway_size"),
                    "p_value": p.get("p_value"),
                    "q_value": p.get("q_value"),
                }
                for p in (pw.get("top_direct_pathways") or [])[:5]
            ],
            "network_hubs": [
                {
                    "gene": h.get("gene"),
                    "connected_mutated_count": h.get("connected_mutated_count"),
                    "degree": h.get("degree"),
                    "avg_ppi_score": h.get("avg_ppi_score"),
                    "q_value": h.get("q_value"),
                }
                for h in (pw.get("network_hub_targets") or [])[:5]
            ],
        },
        "assessment": {
            "num_clones": clones.get("num_clones"),
            "shannon_diversity": clones.get("shannon_diversity"),
            "estimated_purity": clones.get("estimated_purity"),
            "low_vaf_mutation_count": clones.get("low_vaf_mutation_count"),
            "trunk": {
                "clone_id": (trunk or {}).get("clone_id"),
                "name": (trunk or {}).get("name"),
                "role": (trunk or {}).get("role"),
                "vaf": (trunk or {}).get("vaf"),
                "ccf": (trunk or {}).get("ccf"),
                "mutation_count": (trunk or {}).get("mutation_count"),
                "mutated_genes": (trunk or {}).get("mutated_genes") or [],
            } if trunk else None,
            "branches": [
                {
                    "clone_id": b.get("clone_id"),
                    "name": b.get("name"),
                    "role": b.get("role"),
                    "vaf": b.get("vaf"),
                    "ccf": b.get("ccf"),
                    "mutation_count": b.get("mutation_count"),
                    "monotherapy_final_share_pct": b.get("monotherapy_final_share_pct"),
                    "rotation_final_share_pct": b.get("rotation_final_share_pct"),
                    "expands_under_monotherapy": b.get("expands_under_monotherapy"),
                    "evidence_note": b.get("evidence_note"),
                    "evidence_ref": b.get("evidence_ref"),
                }
                for b in branches
            ],
            "forecasts": [
                {
                    "clone_id": f.get("clone_id"),
                    "outcome": f.get("outcome"),
                    "monotherapy_final_share_pct": f.get("monotherapy_final_share_pct"),
                    "rotation_final_share_pct": f.get("rotation_final_share_pct"),
                    "basis": f.get("basis"),
                }
                for f in forecast_nodes
            ],
            "rotation_kpis": {
                "available": kpis.get("available"),
                "burden_reduction_pct": kpis.get("burden_reduction_pct"),
                "monotherapy_final_burden": kpis.get("monotherapy_final_burden"),
                "rotation_final_burden": kpis.get("rotation_final_burden"),
                "relapse_delay_steps": kpis.get("relapse_delay_steps"),
                "switch_step": schedule.get("switch_step"),
                "cycle_length": schedule.get("cycle_length"),
                "drugs_used": schedule.get("drugs_used"),
                "total_steps": schedule.get("total_steps"),
                "latent_resistant_seeded": kpis.get("latent_resistant_seeded"),
                "hidden_resistant_branch": {
                    "clone_id": low_vaf.get("clone_id"),
                    "name": low_vaf.get("name"),
                    "starting_vaf": low_vaf.get("baseline_vaf"),
                    "baseline_ccf": low_vaf.get("baseline_ccf"),
                    "mutated_genes": low_vaf.get("mutated_genes") or [],
                    "monotherapy_final_share_pct": low_vaf.get("monotherapy_final_share_pct"),
                    "rotation_final_share_pct": low_vaf.get("rotation_final_share_pct"),
                } if low_vaf else None,
            },
            "simulation_summary": {
                "monotherapy_relapse_step": summary.get("monotherapy_relapse_step"),
                "rotation_relapse_step": summary.get("rotation_relapse_step"),
                "monotherapy_final_burden": summary.get("monotherapy_final_burden"),
                "rotation_final_burden": summary.get("rotation_final_burden"),
                "relapse_threshold": sim.get("relapse_threshold"),
            },
        },
        "plan": {
            "sensitivity_rows": [
                {
                    "biomarker": r.get("biomarker"),
                    "origin": r.get("origin"),
                    "clone_context": r.get("clone_context"),
                    "predicted_therapy": r.get("predicted_therapy"),
                    "call": r.get("call"),
                    "evidence_ref": r.get("evidence_ref"),
                }
                for r in sensitivity_rows[:8]
            ],
            "resistance_rows": [
                {
                    "biomarker": r.get("biomarker"),
                    "origin": r.get("origin"),
                    "clone_context": r.get("clone_context"),
                    "predicted_therapy": r.get("predicted_therapy"),
                    "call": r.get("call"),
                    "evidence_ref": r.get("evidence_ref"),
                }
                for r in resistance_rows[:8]
            ],
            "actionable_mutated_genes": ev.get("actionable_mutated_genes") or [],
            "actionable_hub_genes": ev.get("actionable_hub_genes") or [],
            "evidence_sources": ev.get("sources") or [],
        },
    }


# --------------------------------------------------------------------------- #
# deterministic renderer
# --------------------------------------------------------------------------- #
def _render_markdown(d: dict) -> dict:
    o, a, p = d["objective"], d["assessment"], d["plan"]
    kp, sm = a["rotation_kpis"], a["simulation_summary"]

    # ---- S ----
    subjective = d["patient_context"] if d["patient_context"] else NO_CONTEXT_NOTE

    # ---- O ----
    sig_lines = [
        f"- **{s['signature']}** — {_pct(s['contribution_pct'])} of the mutational burden "
        f"({_num(s['estimated_mutations'], 1)} estimated mutations)"
        for s in o["top_signatures"]
    ]
    pw_lines = [
        f"- **{p_['pathway_name']}** (`{p_['pathway_id']}`) — {p_['hit_count']}/{p_['pathway_size']} "
        f"genes mutated, {_pval(p_['p_value'])}"
        + (f", q = {_num(p_['q_value'], 4)}" if p_.get("q_value") is not None else "")
        for p_ in o["top_pathways"]
    ]
    hub_lines = [
        f"- **{h['gene']}** — unmutated hub, {h['connected_mutated_count']} mutated neighbours "
        f"of degree {h['degree']} (mean STRING score {_num(h['avg_ppi_score'], 3)})"
        for h in o["network_hubs"]
    ]
    objective = "\n".join([
        f"**Sample:** {d['sample_label'] or 'not reported'}",
        f"**Somatic variants analysed:** {o['mutation_count'] if o['mutation_count'] is not None else 'not reported'} "
        f"across {o['unique_genes'] if o['unique_genes'] is not None else 'not reported'} unique genes",
        f"**SNVs with usable trinucleotide context:** {o['snvs_with_context'] if o['snvs_with_context'] is not None else 'not reported'}",
        f"**SBS96 reconstruction cosine similarity:** {_num(o['sbs96_cosine_similarity'], 4)}"
        + (f"  _(reference: {o['cosmic_reference']})_" if o["cosmic_reference"] else ""),
        "",
        "**Dominant COSMIC mutational signatures**",
        _bullets(sig_lines, "- No signature exposures were resolved for this sample."),
        "",
        "**Most disrupted Reactome pathways (direct overlap)**",
        _bullets(pw_lines, "- No pathway reached the reporting threshold for this sample."),
        "",
        "**Unmutated STRING network hubs adjacent to mutated genes**",
        _bullets(hub_lines, "- No unmutated hub targets were identified."),
    ])
    if o["signature_warning"]:
        objective += f"\n\n> **Signature caveat:** {o['signature_warning']}"

    # ---- A ----
    trunk = a["trunk"]
    if trunk:
        trunk_line = (
            f"The trunk (clonal) population is **{trunk['clone_id']} — {trunk['role']}** "
            f"at VAF {_num(trunk['vaf'], 4)} (CCF {_num(trunk['ccf'], 3)}), carrying "
            f"{trunk['mutation_count'] if trunk['mutation_count'] is not None else 'an unreported number of'} mutations"
        )
        if trunk["mutated_genes"]:
            trunk_line += f", representative genes: {', '.join(trunk['mutated_genes'][:8])}"
        trunk_line += "."
    else:
        trunk_line = "No trunk clone was resolved from the available VAF distribution."

    branch_lines = [
        f"- **{b['clone_id']} — {b['role']}**: VAF {_num(b['vaf'], 4)}, CCF {_num(b['ccf'], 3)}, "
        f"{b['mutation_count']} mutations; projected final share "
        f"{_pct(b['monotherapy_final_share_pct'])} under monotherapy vs "
        f"{_pct(b['rotation_final_share_pct'])} under rotation"
        + (f". {b['evidence_note']}" if b.get("evidence_note") else "")
        + (f" ({b['evidence_ref']})" if b.get("evidence_ref") else "")
        for b in a["branches"]
    ]
    forecast_lines = [
        f"- **{f['clone_id']} → {f['outcome']}**: "
        f"{_pct(f['monotherapy_final_share_pct'])} under monotherapy vs "
        f"{_pct(f['rotation_final_share_pct'])} under rotation"
        for f in a["forecasts"]
    ]

    hidden = kp["hidden_resistant_branch"]
    if hidden and hidden.get("clone_id"):
        hidden_line = (
            f"A low-VAF resistant branch was flagged: **{hidden['clone_id']}** "
            f"({hidden.get('name') or 'unnamed'}), starting VAF {_num(hidden['starting_vaf'], 4)}, "
            f"projected to reach {_pct(hidden['monotherapy_final_share_pct'])} of the tumour under "
            f"continuous monotherapy but held to {_pct(hidden['rotation_final_share_pct'])} under rotation."
        )
    else:
        hidden_line = "No low-VAF resistant branch was flagged by the rotation analysis."

    if kp.get("available"):
        lv_line = (
            f"The Lotka-Volterra competition model projects a final tumour burden of "
            f"{_num(kp['monotherapy_final_burden'], 4)} of carrying capacity under continuous "
            f"monotherapy versus {_num(kp['rotation_final_burden'], 4)} under alternating rotation "
            f"— a **{_pct(kp['burden_reduction_pct'], 1)} reduction**. "
            f"First drug switch at **step {kp['switch_step']}** "
            f"(cycle length {kp['cycle_length']} steps over {kp['total_steps']} steps, "
            f"agents: {', '.join(kp['drugs_used'] or []) or 'not reported'}). "
            f"Relapse is delayed by {kp['relapse_delay_steps']} steps "
            f"(monotherapy relapse — {_step(sm['monotherapy_relapse_step'])}; "
            f"rotation relapse — {_step(sm['rotation_relapse_step'])}; "
            f"relapse threshold {_num(sm['relapse_threshold'], 2)} of capacity)."
        )
    else:
        lv_line = "The therapy rotation simulation was not available for this sample."

    if kp.get("latent_resistant_seeded"):
        lv_line += (
            "\n\n> **Note:** only one clone was resolved, so a latent resistant subpopulation was "
            "seeded by the simulator to permit evolutionary analysis. The resistant branch below is "
            "a modelling construct, not an observed subclone."
        )

    assessment = "\n".join([
        f"**Clonal architecture:** {a['num_clones'] if a['num_clones'] is not None else 'an unreported number of'} "
        f"clone(s) resolved; Shannon diversity **{_num(a['shannon_diversity'], 4)}**; "
        f"estimated purity {_num(a['estimated_purity'], 3)}; "
        f"{a['low_vaf_mutation_count'] if a['low_vaf_mutation_count'] is not None else 'an unreported number of'} low-VAF mutations.",
        "",
        trunk_line,
        "",
        "**Branch subclones**",
        _bullets(branch_lines, "- No branch subclones were resolved."),
        "",
        "**Resistance forecast**",
        _bullets(forecast_lines, "- No forecast outcomes were produced."),
        "",
        hidden_line,
        "",
        lv_line,
    ])

    # ---- P ----
    def _rows(rows):
        return [
            f"- **{r['biomarker']}** ({r['clone_context']}) → _{r['predicted_therapy']}_ "
            f"— {r['call']} [{r['evidence_ref']}]"
            for r in rows
        ]

    plan = "\n".join([
        "**Candidate targeted therapies (CIViC-linked)**",
        _bullets(_rows(p["sensitivity_rows"]), "- No sensitivity-direction CIViC evidence matched this profile."),
        "",
        "**Resistance alerts**",
        _bullets(_rows(p["resistance_rows"]), "- No resistance-direction CIViC evidence matched this profile."),
        "",
        f"**Actionable mutated genes:** {', '.join(p['actionable_mutated_genes']) or 'none identified'}",
        f"**Actionable network hub genes:** {', '.join(p['actionable_hub_genes']) or 'none identified'}",
        "",
        "**Sequencing strategy implication**",
        (
            f"- Rotation is projected to outperform monotherapy; consider the switch point at step "
            f"{kp['switch_step']} as the modelled decision boundary."
            if kp.get("available") and kp.get("switch_step") is not None
            else "- No rotation schedule was produced for this sample."
        ),
        "- All therapy associations above are computational matches to CIViC evidence records, "
        "not treatment recommendations. Each requires molecular tumour board review against "
        "disease context, prior therapy and trial eligibility.",
    ])

    # ---- Patient-friendly ----
    friendly_bits = []
    friendly_bits.append(
        f"We looked at {o['mutation_count'] if o['mutation_count'] is not None else 'the'} DNA changes in this tumour sample."
    )
    if o["top_signatures"]:
        friendly_bits.append(
            f"The pattern of those changes most closely matches a process labelled "
            f"{o['top_signatures'][0]['signature']}, which accounts for about "
            f"{_pct(o['top_signatures'][0]['contribution_pct'], 0)} of them."
        )
    if a["num_clones"]:
        friendly_bits.append(
            f"The tumour appears to contain {a['num_clones']} distinct cell group(s) rather than one uniform mass."
        )
    if hidden and hidden.get("clone_id"):
        friendly_bits.append(
            "One of these groups is currently very small but is the kind that tends to survive a single "
            "drug and grow back later."
        )
    if kp.get("available"):
        friendly_bits.append(
            f"In a computer simulation, alternating between two drugs left roughly "
            f"{_pct(kp['burden_reduction_pct'], 0)} less tumour at the end than staying on one drug."
        )
    friendly_bits.append(
        "This is a research analysis produced by software. It is not a diagnosis and not a treatment "
        "plan; a clinician must review it."
    )
    patient_summary = " ".join(friendly_bits)

    sections = {
        "subjective": subjective,
        "objective": objective,
        "assessment": assessment,
        "plan": plan,
        "patient_summary": patient_summary,
    }
    markdown = "\n\n".join([
        f"# Clinical SOAP Note — {d['sample_label'] or 'Unlabelled sample'}",
        f"_Generated {d['generated_at_utc']} · OncoEvoAI MED-03 · research use only_",
        "## S — Subjective", subjective,
        "## O — Objective", objective,
        "## A — Assessment", assessment,
        "## P — Plan", plan,
        "## Patient-Friendly Summary", patient_summary,
    ])
    return {"sections": sections, "markdown": markdown}


# --------------------------------------------------------------------------- #
# Public: deterministic note
# --------------------------------------------------------------------------- #
def build_deterministic_soap(pipeline_result: dict, patient_context: str = "") -> dict:
    """
    Render the offline S/O/A/P note directly from the pipeline result.

    Every figure is read out of ``pipeline_result``; nothing is inferred and
    nothing is filled in from model priors. Where a section of the pipeline is
    missing or empty the note says so rather than inventing a plausible value.
    """
    structured = _extract(pipeline_result, patient_context)
    rendered = _render_markdown(structured)
    out = dict(rendered["sections"])
    out["markdown"] = rendered["markdown"]
    out["structured"] = structured
    out["sample_label"] = structured["sample_label"]
    out["generated_at_utc"] = structured["generated_at_utc"]
    return out


# --------------------------------------------------------------------------- #
# Public: grounding verifier
# --------------------------------------------------------------------------- #
def _tokens_from_facts(pipeline_result: dict, facts: dict) -> list:
    """
    The facts an LLM rewrite must carry through verbatim.

    Deliberately drawn from the compact payload the model was given, so the
    check can only ever ask for something the model actually saw.
    """
    toks = []
    for sig in (facts.get("top_signatures") or []):
        if sig.get("signature"):
            toks.append(str(sig["signature"]))
    cos = facts.get("sbs96_cosine_similarity")
    if cos is not None:
        toks.append(str(cos))
    for row in (facts.get("tumor_board") or []):
        bio = str(row.get("biomarker") or "")
        # Leading symbol of "GENE (Profile)" / "SBS36 (26.77%)"
        m = re.match(r"^([A-Z0-9][A-Za-z0-9_.-]{1,15})\b", bio)
        if m:
            toks.append(m.group(1))
        for eid in re.findall(r"\bEID\d+\b", str(row.get("evidence_ref") or "")):
            toks.append(eid)
    for hub in (facts.get("network_hubs") or []):
        if hub.get("gene"):
            toks.append(str(hub["gene"]))
    seen, uniq = set(), []
    for t in toks:
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def verify_soap_grounding(soap_text: str, required_facts) -> dict:
    """
    Confirm every required fact appears verbatim in the generated text.

    ``required_facts`` may be a list of tokens or the compact facts dict, in
    which case the tokens are derived from it. Matching is word-boundary based
    so "TP53" does not match inside "TP53BP1", and numeric strings such as a
    cosine similarity must appear exactly as computed.
    """
    if isinstance(required_facts, dict):
        tokens = _tokens_from_facts({}, required_facts)
    else:
        tokens = [str(t) for t in (required_facts or [])]

    text = soap_text or ""
    missing = []
    for tok in tokens:
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(tok) + r"(?![A-Za-z0-9_])"
        if not re.search(pattern, text):
            missing.append(tok)

    passed = (len(missing) == 0) and len(tokens) > 0
    return {
        "passed": passed,
        "missing_tokens": missing,
        "checked_count": len(tokens),
        "status": "PASS" if passed else "FALLBACK_TRIGGERED",
    }


# --------------------------------------------------------------------------- #
# Compact facts handed to an LLM
# --------------------------------------------------------------------------- #
def _compact_facts(structured: dict) -> dict:
    """A small, bounded payload: enough to write the note, nothing more."""
    o, a, p = structured["objective"], structured["assessment"], structured["plan"]
    kp = a["rotation_kpis"]
    rows = (p["sensitivity_rows"] or []) + (p["resistance_rows"] or [])
    return {
        "sample_label": structured["sample_label"],
        "patient_context": structured["patient_context"],
        "mutation_count": o["mutation_count"],
        "unique_genes": o["unique_genes"],
        "sbs96_cosine_similarity": o["sbs96_cosine_similarity"],
        "cosmic_reference": o["cosmic_reference"],
        "top_signatures": o["top_signatures"][:5],
        "top_pathways": o["top_pathways"][:5],
        "network_hubs": o["network_hubs"][:5],
        "num_clones": a["num_clones"],
        "shannon_diversity": a["shannon_diversity"],
        "trunk": a["trunk"],
        "branches": a["branches"],
        "forecasts": a["forecasts"],
        "rotation_kpis": {
            "burden_reduction_pct": kp["burden_reduction_pct"],
            "switch_step": kp["switch_step"],
            "relapse_delay_steps": kp["relapse_delay_steps"],
            "hidden_resistant_branch": kp["hidden_resistant_branch"],
        },
        "tumor_board": rows[:8],
    }


_GROUNDING_PROMPT = (
    "You are formatting an oncology SOAP note from findings that were already "
    "computed. Rewrite them as clean clinical prose.\n"
    "ABSOLUTE RULES:\n"
    "1. Never introduce a drug, gene, signature, pathway, citation, evidence ID, "
    "percentage or score that is not present in the JSON.\n"
    "2. Never change a number. Reproduce every value and every identifier "
    "(signature IDs, gene symbols, EID citations, cosine similarity) EXACTLY as "
    "written, character for character.\n"
    "3. Never state a diagnosis, prognosis or treatment decision.\n"
    "4. If a field is absent, say the analysis did not produce it. Do not guess.\n"
    "5. Use exactly these five headings: ## S - Subjective, ## O - Objective, "
    "## A - Assessment, ## P - Plan, ## Patient-Friendly Summary.\n"
    "6. Keep research-use-only framing and clinical qualifiers such as "
    "'associated with sensitivity' and 'subclonal'.\n"
)


def _build_prompt(facts: dict, deterministic_markdown: str) -> str:
    return (
        _GROUNDING_PROMPT
        + "\nJSON findings:\n"
        + json.dumps(facts, indent=2, default=str)
        + "\n\nA correct deterministic rendering of the same findings follows. "
          "Improve only the prose; do not alter any value:\n"
        + deterministic_markdown
    )


# --------------------------------------------------------------------------- #
# Backend 2: Ollama
# --------------------------------------------------------------------------- #
def _run_ollama(facts: dict, deterministic_markdown: str) -> tuple:
    model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    payload = json.dumps({
        "model": model,
        "prompt": _build_prompt(facts, deterministic_markdown),
        "stream": False,
        "options": {"temperature": 0.0},
    }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL, data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        # Empty ProxyHandler: this request must only ever reach the loopback.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=OLLAMA_TIMEOUT_SECONDS) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        text = (body.get("response") or "").strip()
        if len(text) < 80:
            return None, model, "Ollama returned an empty or too-short response."
        return text, model, None
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return None, model, "Ollama unreachable: " + type(exc).__name__ + ": " + str(exc)
    except (ValueError, json.JSONDecodeError) as exc:
        return None, model, "Malformed Ollama response: " + str(exc)


# --------------------------------------------------------------------------- #
# Backend 3: MedGemma, loaded in-process
# --------------------------------------------------------------------------- #
def _load_medgemma():
    """
    Lazily load the model. torch and transformers are imported HERE and nowhere
    else in this module, so importing core.soap stays fast and works on a
    machine with neither installed.
    """
    name = os.environ.get("MEDGEMMA_MODEL", DEFAULT_MEDGEMMA_MODEL)
    if _MEDGEMMA_CACHE["model"] is not None and _MEDGEMMA_CACHE["name"] == name:
        return _MEDGEMMA_CACHE, None

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        return None, "transformers/torch unavailable: " + type(exc).__name__ + ": " + str(exc)

    local_only = os.environ.get("MEDGEMMA_LOCAL_ONLY", "") == "1"
    try:
        if torch.cuda.is_available():
            device, dtype = "cuda", torch.bfloat16
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device, dtype = "mps", torch.float32
        else:
            device, dtype = "cpu", torch.float32

        tok = AutoTokenizer.from_pretrained(name, local_files_only=local_only)
        model = AutoModelForCausalLM.from_pretrained(
            name, local_files_only=local_only, dtype=dtype,
        )
        model.to(device)
        model.eval()
    except Exception as exc:
        return None, "MedGemma load failed: " + type(exc).__name__ + ": " + str(exc)

    _MEDGEMMA_CACHE.update({"model": model, "tokenizer": tok, "name": name, "device": device})
    return _MEDGEMMA_CACHE, None


def _run_medgemma(facts: dict, deterministic_markdown: str) -> tuple:
    name = os.environ.get("MEDGEMMA_MODEL", DEFAULT_MEDGEMMA_MODEL)
    cache, err = _load_medgemma()
    if cache is None:
        return None, name, err
    try:
        import torch
        tok, model, device = cache["tokenizer"], cache["model"], cache["device"]
        prompt = _build_prompt(facts, deterministic_markdown)
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
        inputs = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MEDGEMMA_MAX_NEW_TOKENS,
                do_sample=False,              # deterministic decoding
                temperature=0.0,
                pad_token_id=getattr(tok, "eos_token_id", None),
            )
        gen = out[0][inputs["input_ids"].shape[-1]:]
        text = tok.decode(gen, skip_special_tokens=True).strip()
        if len(text) < 80:
            return None, cache["name"], "MedGemma returned an empty or too-short response."
        return text, cache["name"], None
    except Exception as exc:
        return None, name, "MedGemma inference failed: " + type(exc).__name__ + ": " + str(exc)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def _sections_from_markdown(markdown: str, fallback: dict) -> dict:
    """
    Split a generated note back into S/O/A/P sections.

    Any heading the model failed to emit keeps the deterministic text, so the
    structured fields are never empty even when the prose came from a model.
    """
    out = dict(fallback)
    pattern = re.compile(
        r"^##\s*(S\b|O\b|A\b|P\b|Patient-Friendly Summary)[^\n]*$",
        re.MULTILINE | re.IGNORECASE,
    )
    marks = list(pattern.finditer(markdown or ""))
    key_for = {"s": "subjective", "o": "objective", "a": "assessment",
               "p": "plan", "patient-friendly summary": "patient_summary"}
    for i, m in enumerate(marks):
        label = m.group(1).strip().lower()
        key = key_for.get(label)
        if not key:
            continue
        end = marks[i + 1].start() if i + 1 < len(marks) else len(markdown)
        body = markdown[m.end():end].strip()
        if body:
            out[key] = body
    return out


def generate_soap_note(
    pipeline_result: dict,
    patient_context: str = "",
    llm_backend: str = "deterministic",
    **legacy,
) -> dict:
    """
    Build a grounded SOAP note using one of three backends.

    ``llm_backend`` is "deterministic", "ollama" or "medgemma". The two model
    backends are verified against the facts they were given and fall back to the
    deterministic note on load error, inference error, or failed verification.

    Always returns subjective / objective / assessment / plan / patient_summary /
    markdown / mode / model_name / grounding_check / fallback_reason.
    """
    # Back-compatibility: the earlier signature took use_local_llm=True.
    if legacy.get("use_local_llm") and llm_backend == "deterministic":
        llm_backend = "ollama"

    backend = str(llm_backend or "deterministic").strip().lower()
    base = build_deterministic_soap(pipeline_result, patient_context)
    structured = base["structured"]
    facts = _compact_facts(structured)
    required = _tokens_from_facts(pipeline_result, facts)

    result = {
        "subjective": base["subjective"],
        "objective": base["objective"],
        "assessment": base["assessment"],
        "plan": base["plan"],
        "patient_summary": base["patient_summary"],
        "markdown": base["markdown"],
        "mode": "deterministic_offline",
        "model_name": None,
        # Verified rather than asserted: the deterministic note is grounded by
        # construction, but hardcoding PASS would quietly become a false claim
        # if the template ever stopped emitting one of these tokens.
        "grounding_check": verify_soap_grounding(base["markdown"], required),
        "fallback_reason": None,
        "backend_requested": backend,
        "sample_label": base["sample_label"],
        "generated_at_utc": base["generated_at_utc"],
        "structured": structured,
        "required_facts": required,
    }

    if backend not in BACKENDS:
        result["mode"] = "deterministic_fallback"
        result["fallback_reason"] = "Unknown backend '" + backend + "'; expected one of " + ", ".join(BACKENDS) + "."
        return result
    if backend == "deterministic":
        return result

    runner = _run_ollama if backend == "ollama" else _run_medgemma
    text, model_name, err = runner(facts, base["markdown"])
    result["model_name"] = model_name

    if not text:
        result["mode"] = "deterministic_fallback"
        result["fallback_reason"] = err or "Backend produced no output."
        return result

    check = verify_soap_grounding(text, required)
    result["grounding_check"] = check
    if not check["passed"]:
        result["mode"] = "deterministic_fallback"
        missing = ", ".join(check["missing_tokens"][:8])
        more = "" if len(check["missing_tokens"]) <= 8 else " (+%d more)" % (len(check["missing_tokens"]) - 8)
        result["fallback_reason"] = (
            "Grounding check failed: %d of %d required facts missing from the "
            "generated note [%s%s]. Deterministic note returned instead."
            % (len(check["missing_tokens"]), check["checked_count"], missing, more)
        )
        return result

    result["mode"] = "ollama_verified" if backend == "ollama" else "medgemma_verified"
    result["markdown"] = text
    result.update(_sections_from_markdown(text, {
        "subjective": base["subjective"], "objective": base["objective"],
        "assessment": base["assessment"], "plan": base["plan"],
        "patient_summary": base["patient_summary"],
    }))
    return result
