#!/bin/sh
# Hack4Hack R2 Dark Fleet - full reproduction (MIT, Francisco Angulo de Lafuente). CPU only, ~16 GB RAM box, ~2-3 h.
# Put the unzipped dataset in ./data . Produces submissions/C_bb3_F4F6N1P5P6X3_w10.csv (final candidate) and the other candidates.
# Python env: venv/bin/python (override with PY=...); needs numpy pandas pyarrow lightgbm scikit-learn scipy matplotlib.
# Order matters: sections 1-4 (cleaned models), 5 (BBNORM v1 + pseudo), 6 (BBNORM v3 + final ensemble). Needs fleet3 sets before X3/N1 proxies.
set -e
cd "$(dirname "$0")"
export H4H_ROOT="$(pwd)"
PY=${PY:-venv/bin/python}
mkdir -p feats oof submissions logs seq
DROP=$(cat src/fragile.txt | tr '\n' ' ')
COMMON="--threads ${THREADS:-4} --train_sets train_sim1 train_sim2 --val_set train_sim3 --drop $DROP"
# 1) features: original train/test/unlabelled + 3 Bengal-like re-timed simulations of the Arabian tracks
$PY -W ignore src/features.py
$PY -W ignore src/features.py sim 1 2 3
# 2) GBM models (5-fold CV on simulated validation, then full fit -> test probabilities)
$PY -W ignore src/train.py --name F1_sim12_nofrag --full $COMMON
$PY -W ignore src/train.py --name F4_clean05 --full --clean 0.05 $COMMON
$PY -W ignore src/train.py --name F6_clean10 --full --clean 0.10 $COMMON
$PY -W ignore src/train.py --name F7_clean05_s1 --seed 1 --full --clean 0.05 $COMMON
# 2b) second cleaning round: drop rows whose ensemble OOF prob of their label < 0.03
$PY -W ignore src/train.py --name G2_clean2r03 --full --clean 0.03 --clean_oof F4_clean05 F6_clean10 F7_clean05_s1 $COMMON
# 3) submissions (class weights tuned on OOF for macro-F1) + format check
$PY -W ignore src/make_sub.py C_F1_argmax --models F1_sim12_nofrag --now
$PY -W ignore src/make_sub.py C_F1_w10 --models F1_sim12_nofrag
$PY -W ignore src/make_sub.py C_F4_w10 --models F4_clean05
$PY -W ignore src/make_sub.py C_F4F6_w10 --models F4_clean05 F6_clean10
$PY -W ignore src/make_sub.py C_F4F6G2_w10 --models F4_clean05 F6_clean10 G2_clean2r03        # current best (send LAST)
$PY -W ignore src/cap_sub.py C_F4F6G2_cap9 research_survey=0.09 F4_clean05 F6_clean10 G2_clean2r03   # safe fallback
# 4) honest estimate of the class-weight tuning (half-split) + prior-shift stress test
$PY -W ignore src/xfit_weights.py F4_clean05 F6_clean10 G2_clean2r03
# 5) Bengal fleet normalisation v1 (BBNORM: sog/0.83, dims & length/0.80, GT/0.57, distances/0.83) + pseudo-labels on the
#    unlabelled Bengal tracks. Public LB 10-12: C_F4bbn_w10 0.3724 (vs 0.3546 without), C_bbn_F4F6N1P3_w10 0.3796.
$PY -W ignore src/features.py bbnorm
$PY -W ignore src/features.py fleet                      # train_sim3_fleet: forward fleet-shift validation proxy (V1)
$PY -W ignore src/train.py --name F4_bbn --full --bb _bbn --clean 0.05 --clean_oof F1_sim12_nofrag $COMMON
$PY -W ignore src/train.py --name F6_bbn --full --bb _bbn --clean 0.10 --clean_oof F1_sim12_nofrag $COMMON
$PY -W ignore src/train.py --name N1_G2_bbn --full --bb _bbn --clean 0.03 --clean_oof F4_clean05 F6_clean10 F7_clean05_s1 $COMMON
$PY -W ignore src/train.py --name P3_bbn_pseudo --full --bb _bbn --clean 0.03 --clean_oof F4_clean05 F6_clean10 F7_clean05_s1 --pseudo N1_G2_bbn --pseudo_thr 0.6 --pseudo_w 0.5 $COMMON
$PY -W ignore src/train.py --name P4_bbn_pseudo2 --full --bb _bbn --clean 0.03 --clean_oof F4_clean05 F6_clean10 F7_clean05_s1 --pseudo P3_bbn_pseudo N1_G2_bbn F4_bbn --pseudo_thr 0.55 --pseudo_w 0.6 $COMMON
$PY -W ignore src/make_sub.py C_F4bbn_w10 --models F4_bbn
$PY -W ignore src/make_sub.py C_bbn_F4F6N1P3_w10 --models F4_bbn F6_bbn N1_G2_bbn P3_bbn_pseudo
$PY -W ignore src/make_sub.py C_bbn_F4F6P4_w10 --models F4_bbn F6_bbn P4_bbn_pseudo2
$PY -W ignore src/xfit_weights.py F4_bbn F6_bbn N1_G2_bbn P3_bbn_pseudo
# 6) BBNORM v3 (smooth-speed /0.83 only; ping noise and the <0.5 kn floor untouched; fishing transit >=6 kn unscaled; spread features /0.83).
#    Public LB 10-12: C_F4bb3_w10 0.3774 (v1: 0.3724, none: 0.3546). Fleet-shift validation proxies (Arabian -> Bengal v3 forward model).
$PY -W ignore src/features.py bbnorm3                    # feats/test_bb3, unl_bb3
$PY -W ignore src/features.py fleet3 1 2 3               # Arabian sims at Bengal fleet scale (reverse-direction training + proxy)
$PY -W ignore src/features.py fleet3rt                   # proxy: forward v3 then BBNORM v3 back (ideal correction)
$PY -W ignore src/features.py fleet3rt1                  # proxy: forward v3 then BBNORM v1 back
$PY -W ignore src/train.py --name F4_bb3 --fit_only --bb _bb3 --clean 0.05 --clean_oof F1_sim12_nofrag $COMMON
$PY -W ignore src/train.py --name F6_bb3 --fit_only --bb _bb3 --clean 0.10 --clean_oof F1_sim12_nofrag $COMMON
cp oof/F4_bbn.npy oof/F4_bb3.npy; cp oof/F6_bbn.npy oof/F6_bb3.npy      # same OOF: --bb only changes test/unl features
$PY -W ignore src/train.py --name N1_bb3 --full --bb _bb3 --clean 0.03 --clean_oof F4_clean05 F6_clean10 F7_clean05_s1 --val_extra train_sim3_fleet3 train_sim3_fleet3rt $COMMON
$PY -W ignore src/train.py --name X3_rev_fleet3 --full --clean 0.03 --clean_oof F4_clean05 F6_clean10 F7_clean05_s1 --train_sets train_sim1_fleet3 train_sim2_fleet3 --val_set train_sim3_fleet3 --drop $DROP --threads ${THREADS:-4}
$PY -W ignore src/train.py --name P5_bb3_pseudo --full --bb _bb3 --clean 0.03 --clean_oof F4_clean05 F6_clean10 F7_clean05_s1 --pseudo N1_bb3 --pseudo_thr 0.6 --pseudo_w 0.5 --val_extra train_sim3_fleet3rt $COMMON
$PY -W ignore src/train.py --name P6_bb3_pseudoX --full --bb _bb3 --clean 0.03 --clean_oof F4_clean05 F6_clean10 F7_clean05_s1 --pseudo N1_bb3 X3_rev_fleet3 --pseudo_thr 0.55 --pseudo_w 0.5 --val_extra train_sim3_fleet3rt $COMMON
$PY -W ignore src/make_sub.py C_F4bb3_w10 --models F4_bb3
$PY -W ignore src/make_sub.py C_bb3_F4F6N1P5_w10 --models F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo
$PY -W ignore src/make_sub.py C_bb3_F4F6N1P5X3_w10 --models F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo X3_rev_fleet3
$PY -W ignore src/make_sub.py C_bb3_F4F6P6_w10 --models F4_bb3 F6_bb3 P6_bb3_pseudoX
$PY -W ignore src/make_sub.py C_bb3_F4F6N1P5P6X3_w10 --models F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo P6_bb3_pseudoX X3_rev_fleet3   # FINAL (send last)
$PY -W ignore src/cap_sub.py C_bb3_F4F6N1P5_gd35 going_dark=0.035 F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo
$PY -W ignore src/xfit_weights.py F4_bb3 F6_bb3 N1_bb3 P5_bb3_pseudo P6_bb3_pseudoX X3_rev_fleet3
