# ODA-GAIN: Outage-Aware Generative Imputation for Robust Eddy Covariance Time-Series Gap Filling Under Sensor Failures

**Authors:** Ganeshvar K S, Nithin S, Abishek Arumugam, and Dr. Ayesha SK  
**Affiliation:** School of Computer Science and Engineering, Vellore Institute of Technology, Chennai, India

---

## Overview

This repository contains the official source code, deterministic evaluation masks (`MaskVault`), benchmark result tables, and Overleaf LaTeX manuscript for **ODA-GAIN** (Outage-Duration-Aware Generative Adversarial Imputation Network).

We evaluate 16 classical and deep imputation methods segregated by operational information-access regime (**strictly forward-causal** vs. **retrospective / bidirectional**) across four structured sensor failure scenarios (`S1`–`S4`), seven AmeriFlux eddy covariance towers, and seven environmental variables (`TA`, `RH`, `P`, `SW_IN`, `SWC`, `TS`, `WS`).

---

## Repository Structure

- `src/`: Core implementation (`dataset/`, `features/`, `masking/`, `models/`, `training/`, `baselines/`, `evaluation/`).
- `experiments/`: Benchmark, ablation, statistical bootstrap, and table-generation scripts.
- `tests/`: Unit tests for data integrity, leakage-free scaling, and MDS lookup tiers.
- `data_cache/masks/`: `MaskVault` — 140 SHA-256-verified `.npz` evaluation masks (7 sites × 4 scenarios × 5 seeds).
- `publication_build/tables/`: Authoritative 50-epoch and 15-epoch benchmark, ablation, and contrast CSVs.
- `results/`: MDS (`mds_results.csv`), cross-scenario (`cross_scenario/`), and LOSO (`loso/`) evaluation outputs.
- `manuscript/`: Complete IEEEtran LaTeX manuscript (`main.tex`, `sections/`, `tables/`, `figures/`, `references.bib`).

---

## Dataset Access (AmeriFlux BASE-BADM)

Raw half-hourly eddy covariance records are publicly available from the **AmeriFlux Network** ([https://ameriflux.lbl.gov/](https://ameriflux.lbl.gov/)). Place the downloaded `AMF_<SITE>_BASE-BADM_*.zip` archives in the repository root before running preprocessing:

| Site ID | Site Name | Biome | Role in Study | AmeriFlux Link |
| :--- | :--- | :--- | :--- | :--- |
| `CA-LP1` | Campbell River 1949 Douglas-fir | Evergreen Needleleaf | Tier-1 Core | [AmeriFlux CA-LP1](https://ameriflux.lbl.gov/sites/siteinfo/CA-LP1) |
| `US-Me6` | Metolius Young Pine Burn | Evergreen Needleleaf | Tier-1 Core | [AmeriFlux US-Me6](https://ameriflux.lbl.gov/sites/siteinfo/US-Me6) |
| `US-UMB` | Univ. of Michigan Biological Station | Deciduous Broadleaf | Tier-1 Core | [AmeriFlux US-UMB](https://ameriflux.lbl.gov/sites/siteinfo/US-UMB) |
| `US-ARM` | ARM Southern Great Plains | Cropland | Tier-2 Secondary | [AmeriFlux US-ARM](https://ameriflux.lbl.gov/sites/siteinfo/US-ARM) |
| `US-GLE` | Glacier Lakes Ecosystem Site | Subalpine Forest | Tier-2 Secondary | [AmeriFlux US-GLE](https://ameriflux.lbl.gov/sites/siteinfo/US-GLE) |
| `US-ICs` | Imnavait Creek Watershed | Wet Sedge Tundra | Tier-3 Robustness | [AmeriFlux US-ICs](https://ameriflux.lbl.gov/sites/siteinfo/US-ICs) |
| `US-NR1` | Niwot Ridge Subalpine Forest | Subalpine Forest | Tier-3 Robustness | [AmeriFlux US-NR1](https://ameriflux.lbl.gov/sites/siteinfo/US-NR1) |

*(Raw AmeriFlux archives and binary `.pt` checkpoints are excluded from Git due to GitHub file-size limits.)*

---

## Quickstart

```bash
# 1. Create environment and install dependencies
conda create -n odagain python=3.10 -y
conda activate odagain
pip install -r requirements.txt

# 2. Run unit tests
python -m unittest discover -s tests -p "test_*.py"
```
