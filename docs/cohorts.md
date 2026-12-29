# Evaluation Cohorts and Full-Archive Validation

AsyncWatchNet is evaluated strictly on held-out hospital ECG archives excluded from training and calibration (the **Sealed Test Vault**, totaling 134,881 ECGs across four cohorts on three continents: Germany, the United States, and China), simulated commercial smartwatch hardware and motion noise, and three open real-human wearable ECG repositories (248 evaluated live wearable participants across SJLIFE, WatchMyHeart, and wECGdb; 276 total repository subjects including 28 wECGdb clinical-12-lead-only participants).

> **Full-archive cohorts vs. Salinas-matched case-control virtual trial:** All-comer hospital ECG archives contain mostly non-ischemic inpatient and outpatient tracings (including prior infarct scars, bundle-branch blocks, hypertrophy, and automated cart-statement noise) with very low acute-MI prevalence. For the enriched case-control virtual trial matching Alonso Salinas et al. (38.8% acute STE, 38.8% non-STE active ischemia, 22.3% pure normal) under clean and simulated Apple Watch Series 9 noise, see the summary in [README.md](../README.md) (`make virtual-trial`).

## Held-Out Hospital Cohorts (134,881 ECGs)

| Cohort | Region, Authors & DOI | Held-Out ECGs | High-Level Description |
| :--- | :--- | :---: | :--- |
| **PTB-XL Fold 10** | Germany (Wagner et al., *Sci Data* 2020, [DOI](https://doi.org/10.1038/s41597-020-0495-6)) | 2,198 | Official 10th stratified fold of the PTB-XL 12-lead ECG database with cardiologist-adjudicated SCP-ECG statements (acute MI vs. chronic scars, ischemia, and normal controls). |
| **MIMIC-IV-ECG Fold 9** | Boston, US (Gow et al., *PhysioNet* 2023, [DOI](https://doi.org/10.13026/4nqg-sb35)) | 77,241 | Patient-disjoint held-out fold of Beth Israel Deaconess Medical Center hospital ECGs labelled via deterministic parsing of automated Marquette 12SL cart statements (with negation guards and secondary-STE exclusions). |
| **Georgia G12EC** | Atlanta, US (Perez Alday et al., *PhysioNet/CinC* 2020, [DOI](https://doi.org/10.1088/1361-6579/abc960)) | 10,292 | Completely unseen US hospital 12-lead archive (zero training exposure) with SNOMED-CT diagnostic codes, evaluated separately for primary ST-elevation (excluding benign early repolarization) and territorial ischemia. |
| **Chapman–Shaoxing** | Eastern China (Zheng et al., *PhysioNet* 2022, [DOI](https://doi.org/10.13026/wgex-er52)) | 45,150 | Completely unseen East Asian hospital 12-lead archive (zero training exposure) with SNOMED-CT labels, testing cross-population generalisation across non-overlapping hospital hardware and demographics. |

### Primary Full-Archive Validation (`make audit`, Monotonic 3→4-Lead Step-Up, N = 134,881)

*Primary unsampled evaluation across all 134,881 held-out hospital ECGs (`artifacts/asyncwatchnet_remediation_supplement.json`) under the **Monotonic 3→4-Lead Step-Up** policy (`best_sqi_2.5s_fb_5s`), separating internal patient-disjoint held-out test splits from external zero-shot hospital cohorts:*

| Held-Out Cohort (Split) | Usable ECGs | Mean Scans | Primary AUROC (95% CI) | Non-Missed Cov. (FN) | Urgent Alert Sens. (`T+`) | Ref. Control Spec. (`T+`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PTB-XL Fold 10 (Internal, Germany) | 2,198 | 3.48 | 0.948 (0.921–0.973) | 100.0% (0) | 76.9% | 97.1% |
| MIMIC-IV-ECG Fold 9 (Internal, unsampled) | 77,241 | 3.45 | 0.939 (0.931–0.946) | 97.2% (39) | 51.0% | 98.3% |
| Georgia G12EC — Primary STE (External) | 10,292 | 3.46 | 0.867 (0.832–0.899) | 94.9% (5) | 51.0% | 93.3% |
| Georgia G12EC — Territorial Ischemia (External) | 10,292 | 3.46 | 0.934 (0.927–0.941) | 97.0% (47) | 72.3% | 93.3% |
| Chapman–Shaoxing — Unstaged MI (External) | 45,150 | 3.48 | 0.926 (0.903–0.948) | 98.4% (2) | 65.0% | 93.1% |

*Under Monotonic 3→4-Lead across all 77,241 unsampled MIMIC-IV-ECG Fold 9 tracings, acute pericarditis non-alert (`T−`) error is **0.77%** (`2/259`, `0/254` on escalated 4-lead scans), benign early repolarization false urgent alerts (`T+`) are **2.35%** on Georgia (`n=85`) and **7.20%** on MIMIC Fold 9 (`n=736`), and PTB-XL Fold 10 maintains **100.0%** non-missed coverage across all four commercial smartwatch transfer functions (`AUROC 0.928–0.937`; `artifacts/asyncwatchnet_monotonic_stress_and_ablation.json`).*

### Fast Regression & Threshold-Band Router Summary (`make eval`, Regime-A Adaptive, 20k MIMIC Cap)

*Reported by default `make eval` (`artifacts/asyncwatchnet_clinical_validation.json`) under the companion threshold-band adaptive router (`regime_a_adaptive`, `best_sqi_2.5s_fb_5s`), capping MIMIC-IV Fold 9 at a 20,000-ECG 5.74× mimic-enriched slice (77,640 total evaluated out of 134,881 held-out ECGs); 4-lead AUROCs shown for acute STE (`H0`) and active ischemia (`H1`). The 3-zone columns evaluate **acute MI/STEMI only** on PTB-XL, MIMIC, and Chapman (Georgia has separate rows for ST-Elevation and Territorial Ischemia). For the **combined 1:1 acute MI + non-STE active ischemia** virtual trial, see [README.md](../README.md).*

| Cohort | Evaluated ECGs | 4L Acute STE / Ischemia AUROC | Endpoint Flagged (`T+` or `T?`) | Urgent Alert Sens. (`T+`) | Control Spec. (`T+`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PTB-XL Fold 10 (Germany) | 2,198 | 0.954 / 0.973 | 100.0% | 61.5% | 97.8% |
| MIMIC-IV Fold 9 (Boston, 20k sample) | 20,000 | 0.916 / 0.910 | 95.1% | 45.7% | 98.1% |
| Georgia G12EC (Atlanta, ST-Elevation) | 10,292 | 0.868 / 0.842 | 89.8% | 43.9% | 94.4% |
| Georgia G12EC (Territorial Ischemia) | 10,292 | 0.757 / 0.937 | 96.0% | 64.6% | 94.4% |
| Chapman–Shaoxing (China) | 45,150 | 0.932 / 0.934 | 98.4% | 57.7% | 94.0% |

*Separate non-combined endpoints in `artifacts/asyncwatchnet_clinical_validation.json` (`binary_multi_specificity_sweep`, Regime-A adaptive AUROC): **MIMIC F9** Active Non-STE Ischemia (`H1`, `n=964`) vs. All Controls = `0.972` (Acute MI/STEMI `H0`, `n=1,380` = `0.914`, vs. Pure Normal = `0.971`); **PTB-XL F10** Any Acute Ischemia (`MI/ISC*`, `n=247`) vs. Pure Normal = `0.974` (vs. All Controls = `0.933`); **Georgia 10k** Territorial Non-STE Ischemia (`H1`, `n=1,568`) vs. Pure NSR = `0.973` (Primary STE `H0`, `n=98` = `0.919`).*

## Simulated Smartwatch Hardware & Motion Stress

- **4 Commercial Smartwatch Bode Filters (`ecg-capable-smartwatches`):** Causal minimum-phase transfer functions reconstructed from the open PhysioNet benchtop simulator benchmark published by **J. Recas, M. Buelga Suárez, S. González-Cabeza, M. Sanz-Guerrero, M. Diaz-Vicente, A. Rebolleda Sánchez, L. Piñuel Moreno, and G. L. Alonso Salinas** ([PhysioNet DOI](https://doi.org/10.13026/g59m-vn30); *Biomed Signal Process Control* 2025, [DOI](https://doi.org/10.1016/j.bspc.2025.109373)). The dataset comprises 900 controlled 30 s IEC 60601-2-25 simulator recordings across **Apple Watch Series 9**, **Samsung Galaxy Watch 6**, **Fitbit Sense 2**, and **Withings ScanWatch** against a clinical Philips TC30 reference. *(Note: this PhysioNet release is benchtop simulator data; the group's prospective patient-worn clinical recordings from Alonso Salinas et al., JACC: Advances 2027, and Buelga Suárez et al., JMIR Cardio 2026, are not publicly released.)*
- **MIT-BIH Noise Stress Test Database (`NSTDB`):** Real human electrode-motion (`em`), muscle-artifact (`ma`), and baseline-wander (`bw`) recordings by **G. B. Moody, W. K. Muldrow, and R. G. Mark** (*Comput Cardiol* 1984; PhysioNet), mixed at controlled signal-to-noise ratios (`+12 dB`, `+6 dB`, and `0 dB` intermittent bursts) and paired with empirical sub-0.5 Hz dry-electrode wander (`8.6%` band power).

## Real-Human Wearable External Audits (248 Live Wearable Participants; 276 Repository Subjects)

Because prospective pre-intervention symptomatic smartwatch datasets are not publicly available, real-human wearable audits use three independent open Zenodo repositories:

| Repository | Authors & DOI | Evaluated Sample | Device & Protocol | Role in Validation |
| :--- | :--- | :---: | :--- | :--- |
| **SJLIFE** | O. Akbilgic, I. Karabayir, L. Patterson et al. (USA; [Zenodo DOI](https://doi.org/10.5281/zenodo.16536261), *Data in Brief* 2026) | 91 participants (243 pairs) | Paired clinical 12-lead + live Apple Watch Series 7 | Tests real-world signal-quality pass rate, false-alert control, and undocumented wrist-lead polarity inversions. |
| **WatchMyHeart** | M. Alkhodari & A. H. Khandoker (UAE; [Zenodo DOI](https://doi.org/10.5281/zenodo.20729337)) | 93 participants (184 strips) | 91 Apple Watch Series 7 + 93 Samsung Galaxy Watch 4 | Cross-vendor live dry-electrode signal-quality and specificity check. |
| **wECGdb** | K. Jančiulevičiūtė, D. Sokas, Ž. Abramikas, A. Petrėnas et al. (Lithuania; [Zenodo DOI](https://doi.org/10.5281/zenodo.15235775), *IEEE TBME* / *IEEE JTEHM* 2026) | 92 participants (64 paired wearable) | Sequential wrist-worn dry-electrode ECG (`wI, wIII, wCR3, wCR5`; released as pre-filtered `0.5–100 Hz`, amplitude-scaled average beats) | Post-catheterisation STEMI vs. control evaluation on real sequential asynchronous wearable captures (`12/21` [57.1%] STEMI patients could not complete wearable capture prior to urgent PCI). |

### Stress & Real-Wearable Summary (`make audit` / `make eval-monotonic-stress` / `make wearables`, Primary Monotonic 3→4-Lead)

| Stress / Real-Wearable Check | Result |
| :--- | :--- |
| Heart-Attack Mimic Safety | Acute pericarditis non-alert (`T−`) error 0.77% on unsampled MIMIC F9 (`2/259`, `0/254` on escalated 4-lead scans); benign early repolarization false urgent alerts (`T+`) 2.35% on Georgia (`n=85`) and 7.20% on MIMIC F9 (`n=736`) |
| 4 Commercial Smartwatch Filters | 100.0% non-missed coverage (`0` false negatives) across Apple Watch S9 (`0.936`), Galaxy Watch 6 (`0.937`), Fitbit Sense 2 (`0.928`), and Withings ScanWatch (`0.929`; Monotonic 3→4L AUROC 0.928 to 0.937 on PTB-XL F10) |
| PTB-XL F10 Motion-Noise Ladder | Monotonic 3→4L AUROC `0.948` (clean, 100.0% flagged), `0.939` (+12 dB, 100.0%), `0.919` (+6 dB, 97.4%), `0.875` (0 dB, 97.4%), and `0.952` (0 dB 3 s burst, 100.0%) |
| Live Human Wearables | SJLIFE live Apple Watch S7 (`n=243` pairs): `1.6%` urgent false alerts (`4/243`, `84.8%` zone concordance); wECGdb post-catheterization async wearable (`n=64`, pre-filtered `0.5–100 Hz` amplitude-scaled average beats; `12/21` [57.1%] STEMI patients lacked pre-PCI wearable capture): STEMI AUROC **`0.902`** (`88.9%` flagged, `98.0%` all-control spec., `100.0%` healthy spec., `0` Lead-I/chest polarity false warnings) |

## Reproducing These Benchmarks

- `make virtual-trial`: Run the 4-cohort Salinas-matched case-control virtual trial (`clean_hospital`, `apple_watch_s9_12db`, `apple_watch_s9_6db`).
- `make audit`: Run the primary unsampled full-archive Monotonic `3→4-Lead` evaluation (134,881 ECGs), escalation-policy comparison, and TRIPOD+AI / STARD-AI audits.
- `make eval-monotonic-stress`: Run the Monotonic `3→4-Lead` commercial smartwatch filter, motion-noise, `60 s` drift, and 4-row safety-gate ablation suite.
- `make eval`: Run the fast regression suite (77,640 ECGs at default 20k MIMIC cap under `Regime-A` adaptive routing).
- `make wearables`: Run the live human smartwatch and `LeadPolarityGuardNet` audit on SJLIFE, WatchMyHeart, and wECGdb.
- See [commands.md](commands.md) for the complete command reference, including `make eval-supplement` and `make window-benchmark`.
