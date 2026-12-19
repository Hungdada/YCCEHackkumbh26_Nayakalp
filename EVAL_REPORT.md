# EVAL_REPORT.md (one page, committed at repo root)

## 1. Track & team
- **Track code and title:** MED-03 — Somatic Mutational Signature, Clonal Evolution & Cancer Resistance Forecaster
- **Team name and members:** NAYAKALP — Prince Kori · Vedant Jadhav · Shriraj Deshpande · Aniruddh Parashar · Sarthak Argade
- **Public repo URL & freeze commit:** https://github.com/Hungdada/YCCEHackkumbh26_Nayakalp · `365f1bb70a62d12e83ccd1873e32700c3646fbc1` (`365f1bb`)
- **Live app URL or run command:** `http://127.0.0.1:8000` (`uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`)

## 2. Dataset & split hygiene
- **Datasets & versions:** `data/cohort/data_mutations.txt` (TCGA-ACC, 91 samples, 11,660 variants, 11.6 MB); `data/cosmic/COSMIC_v3.4_SBS_GRCh38.txt` (COSMIC v3.4, 0.2 MB); `data/networks/9606.protein.physical.links.v12.5.txt.gz` (7.0 MB) & `9606.protein.info.v12.5.txt.gz` (1.9 MB, STRING v12.5); `data/reactome/NCBI2Reactome_All_Levels.txt` (76.9 MB); `data/civic/nightly-AcceptedClinicalEvidenceSummaries.tsv` (4.1 MB); `test_uploads/unseen_hotspot_free_demo.maf` (<0.1 MB, synthetic held-out).
- **Split & leakage prevention:** No ML model is trained — NNLS (`scipy.optimize.nnls`), per-sample BIC-GMM, per-sample RWR permutation null, and exact CIViC lookup use zero cross-sample cohort statistics. Raw `data/` is immutable; outputs write to `outputs/`.
- **Random seeds (fixed & logged):** Clonal GMM `random_state=42` (`core/clones.py:21`); pathway permutation null `seed=0` (`core/pathways.py:340`).
- **Blind-input confirmation:** No judge/blind input was seen before the stage run.

## 3. Quantitative table vs. mandatory baselines

| Metric | Our result | Mandatory baseline | Delta | Target met? |
|---|---|---|---|---|
| Signature cosine (synthetic held-out) | 0.9924 | ≥ 0.90 | +0.0924 | yes |
| Signature cosine (TCGA-ACC, n = 91) | 0.8311 (25/91 ≥ 0.90) | ≥ 0.90 | -0.0689 | no |
| Signature cosine (TCGA-ACC, ≥ 20 SNVs) | 0.8572 | ≥ 0.90 | -0.0428 | no |
| Actionable rate (TCGA-ACC, n = 91) | 95.6% | 34.1% (top-10 genes) | +61.5 pts | yes |
| Actionable rate (synthetic hotspot-free) | 100.0% | 0.0% (top-10 genes) | +100.0 pts | yes |

*Note: Pathway-dependent cohort rows reflect the 18 Dec 2026 `eval/eval_results.json` run prior to the RWR 500-permutation update; refresh on `365f1bb` before final freeze. Supporting metrics: 65.9% multiclonal, 0.4764 mean Shannon diversity, 93.7% LV burden reduction, 24.5-step relapse delay.*

## 4. Ablation / failure analysis
- **Biggest single gain:** Broadening from the 10 canonical hotspot genes (34.1%) to full direct CIViC matching (74.7%) gave **+40.6 pts**; adding STRING/Reactome network propagation & signature context reached **95.6%** (**+20.9 pts**).
- **Known failure modes:** (1) Low SNV count degrades/overfits signature cosine (e.g. `TCGA-OR-A5KQ-01`: 0.9196 on 13 SNVs; SNV count is displayed alongside cosine). (2) Lotka–Volterra rate constants always drive branch subclones toward resistance. (3) UI lacks request-ID/`AbortController` guards (wait for landing load before uploading).

## 5. Hardware & runtime notes
- **Environment:** Linux, Python 3.13, 2-core x86-64 CPU, no GPU, 8 GB RAM, peak memory < 2 GB.
- **Latency (on `365f1bb`):** Cold start **5.1 s**; per-patient API **12.9–14.0 s** (mean 13.2 s; ~95% in 500-permutation RWR null); full 91-sample eval ~20 min.
- **Offline readiness:** 100% offline — ~137 MB reference data committed in-repo; no CDN, API key, or network call required. Optional MedGemma SOAP falls back to deterministic notes without `torch`/`transformers`.

## 6. Live demo reproducibility command
```bash
git checkout 365f1bb && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# Full cohort eval: python eval/run_eval.py
