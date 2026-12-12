# Per-class error analysis of an ensemble on the clean OOF and on the fleet-shift proxy (clean-room, MIT)
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import LABELS, per_class; from train import tune_weights
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); L = np.array(LABELS)
tr = pd.read_parquet(f'{R}/feats/train.parquet', columns=['vessel_type']); y = pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(tr.index).values
ms = ['N1_bb3','P5_bb3_pseudo','P6_bb3_pseudoX']; px = 'train_sim3_fleet3rt'
O = np.mean([np.load(f'{R}/oof/{m}.npy') for m in ms], 0); P = np.mean([np.load(f'{R}/oof/{m}__{px}.npy') for m in ms], 0)
w, _ = tune_weights(O, y); pr = L[np.argmax(P*w, 1)]
pc = per_class(y, pr); print(pd.Series(pc).sort_values().round(3).to_string())
print('\nconfusions of the 6 weakest classes (row = true, top 4 predicted, share)')
for c in pd.Series(pc).sort_values().index[:6]:
    m = y == c; vc = pd.Series(pr[m]).value_counts(normalize=True).head(4).round(2).to_dict()
    pm = pr == c; pv = pd.Series(y[pm]).value_counts(normalize=True).head(3).round(2).to_dict()
    print(c, 'n', m.sum(), '-> pred', vc, '| predicted-as-c true:', pv)
