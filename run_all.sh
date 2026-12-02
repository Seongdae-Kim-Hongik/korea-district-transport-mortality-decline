#!/bin/bash
# Order of steps. Requires the environment variables in env.example.sh and the non-public inputs.
set -e
python3 code/01a_code_crosswalk.py
python3 code/01_outcome_expected.py
python3 code/02_panel_and_models.py
python3 kit/kit_prepare.py "$PROJECT_ROOT"
python3 kit/kit_drive.py "$PROJECT_ROOT" first
python3 kit/kit_check.py "$PROJECT_ROOT" shape
python3 kit/kit_drive.py "$PROJECT_ROOT" all
python3 kit/kit_check.py "$PROJECT_ROOT" complete
python3 kit/kit_summary.py "$PROJECT_ROOT"
python3 code/03_descriptive.py
python3 postprocessing/10_numbers.py
python3 postprocessing/11_numbers_extra.py
python3 figures/20_figures.py
