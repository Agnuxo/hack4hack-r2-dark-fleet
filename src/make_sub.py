import os
# Build submission CSV from saved test probabilities (clean-room, MIT).
# usage: make_sub.py OUTNAME --models m1 m2 ... [--em] [--now]
import numpy as np, pandas as pd, sys, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import LABELS, check_submission, macro_f1
from train import tune_weights, em_prior
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2')
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--models', nargs='+'); ap.add_argument('--em', action='store_true')
ap.add_argument('--now', action='store_true', help='no class-weight tuning'); ap.add_argument('--shrink', type=float, default=1.0, help='use w**shrink (damp OOF-tuned class weights)'); a = ap.parse_args()
te = pd.read_parquet(f'{R}/feats/test.parquet', columns=['n']); tr = pd.read_parquet(f'{R}/feats/train.parquet', columns=['n'])
y = pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(tr.index)
oof = np.mean([np.load(f'{R}/oof/{m}.npy') for m in a.models], 0)
pt = np.mean([np.load(f'{R}/oof/{m}_test.npy') for m in a.models], 0)
w = np.ones(18) if a.now else tune_weights(oof, y)[0]**a.shrink
cv = macro_f1(y, np.array(LABELS)[np.argmax(oof*w, 1)])
if a.em:
    prior = oof.mean(0); q, pt = em_prior(pt, prior)
    print('EM test prior', dict(zip(LABELS, q.round(3))))
pred = np.array(LABELS)[np.argmax(pt*w, 1)]
sample = pd.read_csv(f'{R}/data/sample_submission.csv')
sub = pd.DataFrame({'id': te.index, 'label': pred}).set_index('id').reindex(sample.id).reset_index()
path = f'{R}/submissions/{a.out}.csv'; sub.to_csv(path, index=False)
ok, dist = check_submission(path, sample.id)
info = dict(file=path, models=a.models, em=a.em, shrink=a.shrink, now=a.now, cv_oof_f1=round(cv, 4), format_ok=ok, pred_dist=dist)
print(json.dumps(info)); open(f'{R}/submissions/{a.out}.json', 'w').write(json.dumps(info, indent=1))
