# Hack4Hack ML Challenge · Round 2 "Dark Fleet" — solution code

Author: Francisco Angulo de Lafuente · License: MIT (see `LICENSE`) · Provenance / clean-room notes: `PROCEDENCIA.md`

## Contents
- `run_all.sh` — full reproduction pipeline (CPU only). Fixed on 11-12-2026 (see below).
- `src/` — own code: feature builder + domain simulator (`features.py`), local macro-F1 evaluator and format checker
  (`evaluator.py`), LightGBM trainer with label cleaning and pseudo-labels (`train.py`), submission builders
  (`make_sub.py`, `cap_sub.py`), honest half-split weight evaluation (`xfit_weights.py`), diagnostics.
- `requirements.txt` — library versions used for the reproduction check.
- `submission/C_bb3_F4F6N1P5P6X3_w10.csv` — final candidate (ensemble F4_bb3 + F6_bb3 + N1_bb3 + P5_bb3_pseudo +
  P6_bb3_pseudoX + X3_rev_fleet3, class weights tuned on OOF for macro-F1).
- The competition dataset is **not** included.

## Reproduction
```sh
python3 -m venv venv && venv/bin/pip install -r requirements.txt
unzip dataset_r2.zip -d data          # competition data -> ./data
sh run_all.sh                          # THREADS=4 by default; writes feats/, oof/, submissions/
```
The final file is `submissions/C_bb3_F4F6N1P5P6X3_w10.csv` (step 6 of `run_all.sh`).

## Quick check of the final file (without retraining)
Copy the saved intermediate artefacts `feats/` and `oof/` and the competition data (`data/`) into this folder, then run
`sh reproduce_final_from_artifacts.sh`. It rebuilds the section-6 submissions in `submissions/`.

## Fix applied (11-12-2026)
`run_all.sh` called `src/cap_sub.py C_F4F6G2_cap9 research_survey 0.09 ...` (old positional syntax), but `cap_sub.py`
had been generalised to `OUT CLASS=CAP[,CLASS=CAP...] models...`, so the run stopped at step 3 with
`IndexError: list index out of range`. Fix: the call now uses `research_survey=0.09`, and `cap_sub.py` also accepts the
old positional form. Note: `C_F4F6G2_cap9.csv` is only an intermediate safe-fallback file; the current `cap_sub.py`
shrinks the capped class weight by 0.93 per step (the older version used 0.9), so that fallback file can differ slightly
from the one saved earlier. The final file does not depend on `cap_sub.py`.

## Reproduction check (11-12-2026)
Rebuilding the final submissions from the saved intermediate artefacts (`feats/`, `oof/`) gives
`C_bb3_F4F6N1P5P6X3_w10.csv` identical byte for byte to the delivered file
(SHA-256 `f161de15f4ecdbe4ba5c34614bc71fd1d604e38c73c56b765836d128d821f2e8`).
A full retrain from scratch on another machine can give slightly different predictions: the feature tables differ at
~1e-12 (floating-point summation order across library builds), and the iterative label cleaning amplifies such tiny
differences.
