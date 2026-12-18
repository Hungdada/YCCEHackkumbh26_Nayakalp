# MED-03 Cohort & Live-Stage Evaluation Report

- **Cohort:** `data/cohort/data_mutations.txt` (91 patients, 11,660 mutations)
- **Efficiency (CPU, 100% Offline):** 2.54s one-time reference load | **0.225s / patient** (20.44s total)

## 1. Head-to-Head vs. Naive Top-10 Canonical Oncogene Baseline (91 TCGA Patients)

| Method | Patients with Actionable Subtype / Therapy Signal | Lift vs. Baseline |
| :--- | ---: | ---: |
| Naive Top-10 Canonical Oncogene Baseline (`TP53, KRAS, PIK3CA, ...`) | **34.1%** | — |
| Direct Mutated Gene CIViC Lookup (All Genes) | 74.7% | +40.6 pts |
| **Our Full Pipeline (CIViC + STRING PPI Hubs + COSMIC Signatures)** | **95.6%** | **+61.5 pts** |

## 2. Live Stage Pass/Fail: Synthetic Mixed Tumors (Zero Canonical Hotspots)

- **Mean COSMIC SBS96 Cosine Similarity:** **0.9924** (Target `>= 0.90` -> **PASS**)
- **Actionable Drug-Sensitivity Prediction:** Top-10 Baseline **0.0%** vs. Our Pipeline **100.0%**
- **Trunk + Low-VAF Resistant Branch Recovery:** **PASS**
- **Stage Rehearsal MAF Saved:** `test_uploads/unseen_hotspot_free_demo.maf`

| Synthetic Tumor | Hidden Signature Mix | Cosine | Top Recovered | Clones | Low-VAF Muts | Rotation Drop | Top-10 Hit | Our Pipeline |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :---: | :---: |
| `SYNTH-HRD-01` | SBS3:55%, SBS1:45% | **0.9935** | SBS1, SBS3, SBS39 | 2 | 182 | 94.5% | No | **Yes** |
| `SYNTH-MMR-02` | SBS6:50%, SBS15:25%, SBS1:25% | **0.995** | SBS6, SBS1, SBS15 | 2 | 168 | 94.5% | No | **Yes** |
| `SYNTH-MIX-03` | SBS3:40%, SBS6:35%, SBS1:25% | **0.9915** | SBS6, SBS1, SBS87 | 2 | 182 | 94.5% | No | **Yes** |
| `SYNTH-BER-04` | SBS30:55%, SBS1:45% | **0.9952** | SBS30, SBS1, SBS42 | 2 | 168 | 94.5% | No | **Yes** |
| `SYNTH-MMR-05` | SBS26:50%, SBS44:25%, SBS1:25% | **0.9868** | SBS26, SBS44, SBS1 | 2 | 168 | 94.5% | No | **Yes** |

## 3. Real Cohort Clonal & Signature Metrics

| Metric | Value |
| :--- | ---: |
| Mean COSMIC SBS96 Cosine Similarity (All Samples / >=20 SNVs) | 0.8311 / 0.8572 |
| Multi-Clonal Tumors Detected (>=2 Clones) | 65.9% |
| Mean Intra-Tumor Shannon Diversity | 0.4764 |
| Mean Tumor Burden Reduction (Rotation vs. Monotherapy) | 93.7% |
| Mean Relapse Delay with Rotation | +24.5 steps |
