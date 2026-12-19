# yccehackhumb_Nayaklap
# OncoEvoAI (MED-03)

Offline clinical-oncology decision support by **Team NAYAKALP** (HackKumbh 2026). From one `.maf`/`.vcf` file, it outputs COSMIC v3.4 mutational signatures, STRING/Reactome pathway disruption, clonal architecture with Lotka–Volterra resistance forecasting, and CIViC-cited therapy evidence. On 91 TCGA-ACC samples, actionable coverage rises from **34.1%** (10-gene baseline) to **95.6%**. Not a diagnosis, treatment recommendation, or validated clinical device.

Python 3.15.3 (what your venv uses; verified working on 3.13 too)
11 pinned packages — fastapi, uvicorn, python-multipart, pandas, numpy, scipy, scikit-learn, networkx, matplotlib, plotly, pyfish
No internet required at any point, and no API keys
Reference data ships in the repo — COSMIC v3.4, STRING v12.5, Reactome, CIViC and the TCGA cohort are all committed, so a clone is self-contained (~137 MB)
Optional: torch + transformers only for the MedGemma SOAP backend. Without them that engine falls back to the deterministic note, which is intended behaviour.

## Quickstart (Offline)

```bash
git clone [https://github.com/Hungdada/YCCEHackkumbh26_Nayakalp.git](https://github.com/Hungdada/YCCEHackkumbh26_Nayakalp.git)
cd YCCEHackkumbh26_Nayakalp
git checkout 365f1bb
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
