# yccehackhumb_Nayaklap
OncoEvoAI turns one cancer mutation file into four clinical answers: what mutational process drove the cancer, which pathways and network hubs are disrupted, which cell populations exist and which survives a single drug, and which published evidence applies — with a CIViC evidence ID on every therapy claim.

Standard practice checks ~10 canonical genes. Across 91 public datasets that baseline flagged something actionable in 34.1% of patients; the full pipeline flagged 95.6%. The whole stack runs offline — no CDN, no API key, no patient data leaving the machine.

Built by Team NAYAKALP for HackKumbh 2026, problem statement MED-03. Decision support for a clinical team — not a diagnosis, and not a treatment recommendation.

Offline clinical-oncology pipeline. Reads a cancer mutation file (.maf/.vcf) and
returns COSMIC v3.4 mutational signatures, STRING/Reactome pathway disruption,
clonal evolution with drug-resistance forecasting, and CIViC-cited therapy
evidence — in under a second per patient, with no network calls. HackKumbh 2026 · MED-03.

Requirements to run
bash
git clone 
https://github.com/Hungdada/YCCEHackkumbh26_Nayakalp.git
cd YCCEHackkumbh26_Nayakalp
python -m venv .venv
.venv\Scripts\activate          # Windows   (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
python -m uvicorn app.main:app --reload

Then open http://127.0.0.1:8000.

Python 3.15.3 (what your venv uses; verified working on 3.13 too)
11 pinned packages — fastapi, uvicorn, python-multipart, pandas, numpy, scipy, scikit-learn, networkx, matplotlib, plotly, pyfish
No internet required at any point, and no API keys
Reference data ships in the repo — COSMIC v3.4, STRING v12.5, Reactome, CIViC and the TCGA cohort are all committed, so a clone is self-contained (~137 MB)
Optional: torch + transformers only for the MedGemma SOAP backend. Without them that engine falls back to the deterministic note, which is intended behaviour.

