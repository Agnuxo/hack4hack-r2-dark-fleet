# Stage-2 stacker on the ensemble OOF probabilities + raw features, on the confusable fishing-behaviour classes (clean-room, MIT)
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import LABELS, macro_f1; from train import tune_weights, DROP, CAT
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); L = np.array(LABELS)
ms = ['N1_bb3','P5_bb3_pseudo','P6_bb3_pseudoX']; px = 'train_sim3_fleet3rt'
A = pd.read_parquet(f'{R}/feats/train_sim3.parquet'); B = pd.read_parquet(f'{R}/feats/{px}.parquet').reindex(A.index)
y = pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(A.index).values
frag = set(open(f'{R}/src/fragile.txt').read().split())
O = np.mean([np.load(f'{R}/oof/{m}.npy') for m in ms], 0); P = np.mean([np.load(f'{R}/oof/{m}__{px}.npy') for m in ms], 0)
w, base = tune_weights(O, y)
def design(F, Q):
    cols = [c for c in F.columns if c not in DROP and c not in frag and pd.api.types.is_numeric_dtype(F[c])]
    X = F[cols].copy().reset_index(drop=True)
    for k, l in enumerate(LABELS): X['p_'+l] = Q[:, k]
    return X
XA, XB = design(A, O), design(B, P)
sub = np.array(['fishing' == t for t in A.vessel_type.astype(str)]) | np.isin(y, ['research_survey'])  # fishing hulls + research_survey anywhere
focus = ['research_survey','trawling','longlining','unlicensed_fishing','mpa_fishing','going_dark','purse_seining','catch_transshipment']
m = np.isin(O.argmax(1), [LABELS.index(c) for c in focus]) | (O*w).argmax(1) == 0
m = np.isin((O*w).argmax(1), [LABELS.index(c) for c in focus]); mB = np.isin((P*w).argmax(1), [LABELS.index(c) for c in focus])
print('stack rows', m.sum(), mB.sum())
yi = pd.Series(y).map({l: i for i, l in enumerate(LABELS)}).values
OA = np.zeros_like(O); OB = np.zeros_like(P)
skf = StratifiedKFold(5, shuffle=True, random_state=1)
idx = np.where(m)[0]
for ia, ib in skf.split(idx, yi[idx]):
    ta = idx[ia]; tb = idx[ib]
    d = lgb.Dataset(XA.iloc[ta], yi[ta], categorical_feature=[c for c in CAT if c in XA])
    mdl = lgb.train(dict(objective='multiclass', num_class=18, learning_rate=0.05, num_leaves=15, min_child_samples=20, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3.0, verbose=-1, num_threads=1, seed=0), d, 150)
    OA[tb] = mdl.predict(XA.iloc[tb])
    tbB = tb[mB[tb]]; OB[tbB] = mdl.predict(XB.iloc[tbB])
def blend(base_P, S, msk, a):
    Q = base_P.copy(); Q[msk] = (1-a)*base_P[msk] + a*S[msk]; return Q
for a in (0, 0.3, 0.5, 0.7, 1.0):
    QA = blend(O, OA, m, a); QB = blend(P, OB, mB, a)
    wa, f = tune_weights(QA, y, iters=2)
    print(a, 'clean tuned', round(f, 4), 'proxy with own w', round(macro_f1(y, L[np.argmax(QB*wa, 1)]), 4), 'proxy with base w', round(macro_f1(y, L[np.argmax(QB*w, 1)]), 4), flush=True)
