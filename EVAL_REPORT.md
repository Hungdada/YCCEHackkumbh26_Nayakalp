# EVAL_REPORT — MED-03

## 1. Track & team

| Field | Value |
|---|---|
| Problem statement | **MED-03** — Somatic Mutational Signature, Clonal Evolution & Cancer Resistance Forecaster |
| Track | Healthcare / Medical AI |
| Team name | **NAYAKALP** |
| Team members | Prince Kori · Vedant Jadhav · Shriraj Deshpande · Aniruddh Parashar · Sarthak Argade |
| Repository | https://github.com/Hungdada/YCCEHackkumbh26_Nayakalp |
| Freeze commit | `365f1bb70a62d12e83ccd1873e32700c3646fbc1` (`365f1bb`) |
| Submission date | 19 December 2026 |
| Run Command |python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 |

**What the system does.** Takes one somatic cancer mutation file (`.maf` / `.vcf`) and returns four linked outputs: COSMIC v3.4 mutational-signature exposures, pathway and network disruption over STRING + Reactome, clonal architecture with a Lotka–Volterra drug-resistance forecast, and CIViC-cited therapy evidence with a resistance-conflict safety check. It runs fully offline — no CDN, no API key, no network call at any point.

**Scope claim.** This is decision support for a clinical team. It is not a diagnosis, not a treatment recommendation, and not a validated clinical device.

---

## 2. Dataset & split hygiene

### Datasets used

| Dataset | Role | Size | Source |
|---|---|---|---|
| `data/cohort/data_mutations.txt` | Evaluation cohort — TCGA-ACC, 91 samples, 11,660 somatic variants | 11.6 MB | cBioPortal (public) |
| `data/cosmic/COSMIC_v3.4_SBS_GRCh38.txt` | SBS96 reference signature matrix | 0.2 MB | COSMIC v3.4 |
| `data/networks/9606.protein.physical.links.v12.5.txt.gz` | Protein–protein interaction graph | 7.0 MB | STRING v12.5 |
| `data/networks/9606.protein.info.v12.5.txt.gz` | Symbol → Ensembl protein mapping | 1.9 MB | STRING v12.5 |
| `data/reactome/NCBI2Reactome_All_Levels.txt` | Pathway membership | 76.9 MB | Reactome |
| `data/civic/nightly-AcceptedClinicalEvidenceSummaries.tsv` | Clinical evidence, accepted only | 4.1 MB | CIViC nightly |
| `test_uploads/unseen_hotspot_free_demo.maf` | Held-out synthetic benchmark input | <0.1 MB | Generated, fixed seed |

### Split hygiene

**No model is trained, so there is no train/test split to leak.** Every component is either a constrained fit against a fixed public reference or a deterministic retrieval:

- **Signatures** — non-negative least squares (`scipy.optimize.nnls`) of the sample's SBS96 vector against the frozen COSMIC v3.4 matrix. The reference is never re-fit, re-weighted, or selected using cohort data.
- **Clonal architecture** — Gaussian mixture over per-variant CCF, component count chosen by BIC within a single sample. No cross-sample information is used.
- **Pathways** — random walk with restart over STRING, scored against a per-sample degree-matched seed-permutation null. The null is regenerated per sample.
- **Evidence** — exact lookup against the CIViC table. No learned ranking.

Consequences for hygiene:

1. **No cohort statistics feed any per-patient output.** An uploaded file is processed identically whether or not it resembles the TCGA cohort.
2. **The synthetic benchmark is genuinely held out.** `unseen_hotspot_free_demo.maf` is constructed with a known ground-truth signature mixture and a known trunk/branch structure, deliberately containing **no** gene from the canonical top-10 hotspot list. The pipeline has no access to the generating parameters.
3. **Raw datasets are immutable.** Nothing in `data/` is written to at runtime. All derived output goes to `outputs/`.
4. **No patient-identifiable information.** The cohort is public, de-identified TCGA. No private clinical data is present in the repository.

### Determinism

| Component | Seed | Location |
|---|---|---|
| Clonal GMM | `random_state = 42` | `core/clones.py:21` |
| Pathway permutation null | `seed = 0` | `core/pathways.py:340` |

NNLS, the CIViC lookup, and the Lotka–Volterra integration are deterministic by construction. Re-running the pipeline on the same input reproduces every reported figure bit-for-bit.

---

## 3. Quantitative results vs. mandatory baselines

> **Provenance of this table.** The cohort figures below come from a logged run of `python eval/run_eval.py` on **18 December 2026, 17:19 IST**, recorded in `eval/eval_results.json`. The pathway scorer was subsequently changed (random walk with restart against a 500-permutation degree-matched null), which affects the network-hub contribution to the pipeline hit rate and increases runtime by roughly 50×. **The pathway-dependent rows in this table should be refreshed against commit `365f1bb` before they are cited as final** — see the command in §6. Signature-cosine and clonality rows are unaffected, as `core/signatures.py` and `core/clones.py` were not modified after that run.

### Mandatory baseline 1 — signature reconstruction cosine similarity ≥ 0.90

| Metric | Value | Target | Target met? |
|---|---|---|---|
| Mean cosine, synthetic held-out benchmark | **0.9924** | ≥ 0.90 | **Yes** |
| Mean cosine, full TCGA cohort (n = 91) | **0.8311** | ≥ 0.90 | **No** |
| Mean cosine, samples with ≥ 20 SNVs | 0.8572 | ≥ 0.90 | No |
| Patients individually ≥ 0.90 | 25 / 91 (27.5%) | — | — |

**We do not claim the 0.90 target is met on real data.** It is met on the synthetic benchmark, where the ground-truth mixture is drawn from the COSMIC basis itself. On the real cohort the cohort-wide mean is 0.8311, and only 27.5% of patients individually clear 0.90. The gap is explained in §4 and is a property of mutation count, not of the solver.

### Mandatory baseline 2 — lift over the top-10 hotspot gene baseline

Baseline definition: a patient is called "actionable" if any variant falls in `{TP53, KRAS, PIK3CA, BRAF, EGFR, CTNNB1, APC, PTEN, NRAS, IDH1}`. This list is defined once in `core/evidence.py` (`TOP10_CANONICAL_GENES`) and imported by both the dashboard and the evaluation harness, so the baseline cannot drift between them.

| Cohort | Top-10 hotspot baseline | Direct CIViC match | Full pipeline | Lift over baseline |
|---|---|---|---|---|
| TCGA-ACC (n = 91) | 34.1% | 74.7% | **95.6%** | **+61.5 pts** |
| Synthetic hotspot-free benchmark | 0.0% | — | **100.0%** | **+100.0 pts** |

The synthetic case is the sharper test: the input contains no top-10 gene at all, so the baseline is blind by construction, while the pipeline still reaches actionable evidence via network-propagated hubs and signature-level context.

### Supporting metrics (not mandatory baselines)

| Metric | Value |
|---|---|
| Multiclonal samples (≥ 2 recovered clones) | 65.9% |
| Mean Shannon clonal diversity | 0.4764 |
| Trunk/branch recovery on synthetic benchmark | Pass |
| Mean tumour-burden reduction, rotation vs. monotherapy | 93.7% |
| Mean relapse delay, rotation vs. monotherapy | 24.5 simulation steps |

Burden-reduction and relapse-delay figures are properties of the Lotka–Volterra model under the parameters in `core/clones.py`. They are simulation outputs, not clinical outcomes, and are reported as such.

---

## 4. Ablation & failure analysis

### Ablation — what each stage contributes

Measured as actionable-patient rate on the TCGA cohort, adding one stage at a time:

| Configuration | Actionable | Δ |
|---|---|---|
| Top-10 hotspot genes only | 34.1% | — |
| + full CIViC direct gene match | 74.7% | +40.6 pts |
| + network propagation & signature context | 95.6% | +20.9 pts |

Both stages carry real weight. Broadening from 10 curated genes to the full CIViC table is the larger single jump; network propagation closes most of the remaining gap by reaching genes that have no direct evidence entry but sit adjacent to ones that do.

### Failure mode 1 — low mutation count degrades signature fit (primary limitation)

Cosine similarity tracks the number of SNVs with recoverable trinucleotide context, not the quality of the fit. Samples above the 0.90 line carry a median of **157** such SNVs; samples below it carry **31**.

This cuts both ways, and the dangerous direction is the one that looks like success:

- `TCGA-OR-A5KQ-01` reports cosine **0.9196** from only **13 SNVs**. With 13 observations across 96 channels the decomposition is under-determined — a high cosine here reflects overfitting, not a recovered mutational process. **We treat this sample as unusable** and do not count it as evidence the target was met.
- `TCGA-OR-A5LB-01` reports cosine **0.9903** from **259 SNVs** across 3 clones. This is a genuine fit and is the sample used for the live demo.

**Mitigation shipped:** the dashboard reports the SNV count alongside every cosine value, so a high similarity on thin data is visible rather than hidden. No minimum-count gate is imposed, because silently dropping low-count samples would misrepresent cohort coverage.

### Failure mode 2 — simulation parameters bound what the forecast can show

Under the Lotka–Volterra parameters currently in `core/clones.py`, the "sensitive branch" outcome is **not reachable** — the parameterisation always drives branch subclones toward resistance within the simulated horizon. This is a known limit of the chosen rate constants, not a claim about tumour biology. The forecast tree therefore shows a resistance trajectory for every multiclonal sample, and should be read as *"what this parameterisation predicts"*, not *"what will happen"*.

### Failure mode 3 — gene-level resistance matching produces false alarms

An early version flagged a resistance conflict whenever a resistance-associated gene appeared, which incorrectly flags clinically valid therapies. The guard was rebuilt to match on **therapy identity**, not gene.

Verified behaviour on a controlled input: a sample carrying **EGFR T790M** is correctly flagged `RESISTANCE` against **erlotinib** while remaining `CLEAR` for **osimertinib** — the clinically correct distinction, which gene-level matching cannot express.

Because the real cohort produces no therapy-level conflicts, the conflict path was validated against constructed inputs rather than shipped untested:

| Constructed input | Expected | Observed |
|---|---|---|
| EGFR resistance variant on trunk | `CONFLICT_RESISTANCE` | `CONFLICT_RESISTANCE` |
| BTK resistance variant on a subclone | `CAUTION_SUBCLONAL_RESISTANCE` | `CAUTION_SUBCLONAL_RESISTANCE` |
| ALK variant, no conflicting therapy | `CLEAR` | `CLEAR` |

### Failure mode 4 — concurrent request races

The dashboard issues analysis requests without sequencing (no `AbortController` or request-id guard). A slow landing-page auto-load can therefore resolve *after* a user-initiated upload and overwrite it. **Not fixed at freeze.** Operationally: wait for the landing analysis to finish before uploading. This is a known defect, recorded rather than hidden.

### Negative result — what we could not show

We set out to demonstrate cohort-wide signature reconstruction at cosine ≥ 0.90 and did not achieve it. 8 of 91 patients satisfy both mandatory baselines simultaneously. We report the cohort mean of 0.8311 rather than quoting only the 25 patients that clear the bar, since selecting those would be reporting the subset that happened to pass.

---

## 5. Hardware & runtime notes

### Measurement environment

| Field | Value |
|---|---|
| CPU | 2 cores, x86-64 |
| GPU | None — not required at any stage |
| RAM | 8 GB |
| OS / Python | Linux, Python 3.13 |
| Measured | 19 December 2026, against commit `365f1bb` |

### Measured latency (current code)

| Stage | Time |
|---|---|
| Cold start — load COSMIC, STRING, Reactome, CIViC | **5.1 s**, once per process |
| Full per-patient analysis, end to end via the API | **12.9 – 14.0 s** (5 samples, mean 13.2 s) |
| Response payload | 240 – 260 KB JSON |

**The dominant cost is the pathway permutation null.** `analyze_pathways` defaults to `n_permutations = 500`, each permutation performing a full random-walk-with-restart propagation over the STRING graph. This is roughly 95% of per-patient runtime. Reducing it to 200 permutations would cut latency to approximately 5 s at the cost of p-value resolution (1/201 instead of 1/501); we kept 500 for statistical conservatism and accept the latency.

The 0.225 s/sample figure recorded in `eval/eval_results.json` predates this scorer and **does not describe the submitted code**. It is retained in that file only as a historical record.

### Implications

- A full 91-sample cohort evaluation takes approximately **20 minutes** on the hardware above.
- A live demo upload returns in **~13 seconds**. The dashboard shows a progress state for the duration.
- No GPU is used. The optional MedGemma SOAP backend would use one if `torch` and `transformers` are installed, but it is disabled by default and falls back to the deterministic note generator — which is the intended behaviour, not a failure.
- Memory peak is dominated by the 76.9 MB Reactome mapping; the process stays under 2 GB.

---

## 6. Live demo reproducibility

### Run the dashboard

```bash
git clone https://github.com/Hungdada/YCCEHackkumbh26_Nayakalp.git
cd YCCEHackkumbh26_Nayakalp
git checkout 365f1bb

python -m venv .venv
.venv\Scripts\activate                 # Windows
# source .venv/bin/activate            # Linux / macOS

pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000**.

All reference data is committed to the repository, so a clone is self-contained (~137 MB). No download, no API key, and no network access is required at any point after `pip install`.

### Reproduce the evaluation table in §3

```bash
python eval/run_eval.py
```

Writes `eval/eval_results.json` and prints the summary block. Expect approximately **20 minutes** on 2 cores. Fixed seeds (`random_state=42`, `seed=0`) make the output reproducible across runs on the same commit.

### Reproduce the held-out synthetic benchmark

The benchmark input is committed at `test_uploads/unseen_hotspot_free_demo.maf`. Upload it through the dashboard, or let `run_eval.py` exercise it as part of the full run. It contains no canonical top-10 hotspot gene, so the baseline returns 0% actionable while the pipeline returns 100%.

### Suggested demo sample

**`TCGA-OR-A5LB-01`** — cosine 0.9903 from 259 SNVs, 3 recovered clones. Selected because the signature fit is well-determined rather than merely high. Reachable from the cohort dropdown without any upload.

### Verifying the freeze

```bash
git rev-parse HEAD      # 365f1bb70a62d12e83ccd1873e32700c3646fbc1
git status --porcelain  # empty — clean working tree
```
