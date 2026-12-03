# Analysis code: residence-based transport mortality decline across Korean districts, 2011-2024

This repository contains the code, model settings and model list for a district-level analysis of transport deaths (ICD-10 V01-V99) by the decedent's place of residence in the Republic of Korea. It contains no source data, analysis panels, model results, figures or manuscript text.

## What the code does
1. `code/01a_code_crosswalk.py` builds a crosswalk from the region codes of the Statistics Korea table of deaths by district, cause and sex (KOSIS DT_1B34E13) to the 229 analysis district codes using code rules only (unchanged codes, the 2023 county recoding, merged or renamed districts, sub-city districts, and abolished codes with zero counts). Region names are not used to link rows.
2. `code/01_outcome_expected.py` aggregates deaths to 229 districts through that crosswalk, checks them against the national totals, and computes expected deaths by indirect standardisation using national rates by sex and 18 age groups (KOSIS DT_1B34E01).
3. `code/02_panel_and_models.py` merges the expected counts with the district covariates, standardises the covariates, builds the time-interaction terms and row indicators, computes variance inflation factors, and writes the model list (`model_lists/models.csv`) and settings (`settings/config.json`).
4. `kit/` fits the models with R-INLA one at a time (`kit_drive.py` calls `kit_fit.R`; `kit_kh.R` builds the Knorr-Held interaction constraints), checks that each fit received the expected rows, and summarises the coefficients and robustness counts (`kit_check.py`, `kit_summary.py`). `kit_prepare.py` fixes the model list and hashes before fitting.
5. `code/03_descriptive.py` computes directly standardised national rates, the average annual percentage change and the quintile comparison of district rates in 2011-2013 and 2022-2024.
6. `postprocessing/` collects the numbers reported in the text, and `figures/20_figures.py` draws the figures.

`run_all.sh` lists the order of the steps. Set the environment variables in `env.example.sh` first.

## What cannot be done with this repository alone
- **The analysis cannot be run end to end.** The source tables, the population by sex and age, the district covariate file, the boundary file and the spatial graph are not included. The covariate file was prepared separately from public statistics, and its construction code is not part of this repository.
- Comments were removed from the Python and R code, and internal paths were replaced by environment variables (`PROJECT_ROOT`, `COMMON_DIR`, `SOURCE_DIR`, `BOUNDARY_SHP`, `REFERENCE_DB`). From a clean copy of this repository, `code/`, `postprocessing/` and `figures/` were rerun with the non-public inputs and reproduced the original expected counts, model panel, model list, descriptive tables and reported numbers byte for byte. The model fits in `kit/` were not rerun from the public copy; the public `kit/` files are the fitted versions with comments removed and were syntax-checked.
- The fitting code runs a model only when a hash of the fixed model list is written to `목록/허용.txt` (an authorisation file inside the project folder). This step was used to fit only after the inputs had been checked.

## Notes on the models
- No constant was added to the expected counts or to the offset; this was checked in the expected-count and fitting code.
- Newer versions of R-INLA may shift DIC/WAIC by a few points without changing any incidence rate ratio.

## Archive
All versions of this code are archived on Zenodo under the concept DOI https://doi.org/10.5281/zenodo.24745736. Each release also has its own version DOI on Zenodo.

## Timing and decisions
An earlier analysis of the same outcome, with a different question and partly different covariates, had been carried out before this analysis, and some of its summary results were known. The model list, robustness groups and decision rules in this repository were written and hashed before the models in this analysis were fitted. They should not be read as pre-registered.

## Use of AI
AI tools, including Claude (Anthropic), were used to write, adapt and run the code and to choose and record the model settings.

## Software
R with INLA 25.10.19 (one thread per model); Python 3.9 with pandas, NumPy, SciPy, statsmodels, GeoPandas and Matplotlib.

## Korean identifiers
Korean text is kept where it names source columns, districts, data flags, files, folders and model notes, and in run messages. Changing these identifiers would stop the code from matching the source data.

## Licence
MIT (code only). The source statistics are published by Statistics Korea under their own terms of use.
