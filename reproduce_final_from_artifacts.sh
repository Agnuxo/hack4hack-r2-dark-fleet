#!/bin/sh
# Rebuild only the final submissions from already computed feats/ and oof/ (copied into this folder). Seconds to minutes.
set -e
cd "$(dirname "$0")"
export H4H_ROOT="$(pwd)"
PY=${PY:-venv/bin/python}
mkdir -p submissions
$PY -W ignore src/make_sub.py C_bb3_F4F6N1P5_w10 --models F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo
$PY -W ignore src/make_sub.py C_bb3_F4F6N1P5X3_w10 --models F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo X3_rev_fleet3
$PY -W ignore src/make_sub.py C_bb3_F4F6P6_w10 --models F4_bb3 F6_bb3 P6_bb3_pseudoX
$PY -W ignore src/make_sub.py C_bb3_F4F6N1P5P6X3_w10 --models F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo P6_bb3_pseudoX X3_rev_fleet3
$PY -W ignore src/cap_sub.py C_bb3_F4F6N1P5_gd35 going_dark=0.035 F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo
