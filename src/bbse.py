import os
# Black-box shift estimation (Lipton et al. 2018, published method; own implementation) + evaluation under simulated prior shift. MIT.
import numpy as np, pandas as pd, sys, json
from scipy.optimize import nnls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import LABELS, macro_f1
L = np.array(LABELS)

def confusion(P, y):
    yi = pd.Series(y).map({l: i for i, l in enumerate(LABELS)}).values; pr = P.argmax(1)
    C = np.zeros((18, 18))
    np.add.at(C, (pr, yi), 1)
    return C / len(y), np.bincount(yi, minlength=18)/len(y)   # joint P(pred=i, true=j), source prior

def bbse_prior(Cj, pi, Pt, lam=1e-3):
    mu = np.bincount(Pt.argmax(1), minlength=18)/len(Pt)
    A = Cj / np.maximum(pi, 1e-9)        # P(pred=i | true=j)
    A2 = np.vstack([A, np.sqrt(lam)*np.eye(18)]); b2 = np.r_[mu, np.sqrt(lam)*pi]
    q, _ = nnls(A2, b2); q = np.maximum(q, 1e-4); return q/q.sum()

def adjust(P, q, pi, damp=1.0):
    r = (q/np.maximum(pi, 1e-9))**damp; A = P*r; return A/A.sum(1, keepdims=True)

if __name__ == '__main__':
    R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); models = sys.argv[1:]
    from train import tune_weights
    tr = pd.read_parquet(f'{R}/feats/train.parquet', columns=['n'])
    y = pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(tr.index).values
    P = np.mean([np.load(f'{R}/oof/{m}.npy') for m in models], 0)
    rng = np.random.default_rng(1); res = {}
    idx_by = None
    for rep in range(2):
        h = rng.random(len(y)) < 0.5
        for a, b in [(h, ~h), (~h, h)]:
            Cj, pi = confusion(P[a], y[a]); w, _ = tune_weights(P[a], y[a], iters=2)
            yb, Pb = y[b], P[b]; byc = {c: np.where(yb == c)[0] for c in LABELS}
            for t in range(12):
                if t == 0: idx = np.arange(len(yb))
                else:
                    pri = rng.dirichlet(np.ones(18))*0.7 + 0.3/18; cnt = rng.multinomial(len(yb)//2, pri)
                    idx = np.concatenate([rng.choice(byc[c], k) for c, k in zip(LABELS, cnt) if k])
                Ys, Ps = yb[idx], Pb[idx]; q = bbse_prior(Cj, pi, Ps)
                rules = {'argmax': Ps, 'w': Ps*w, 'bbse': adjust(Ps, q, pi), 'bbse_w': adjust(Ps, q, pi)*w,
                         'bbse05_w': adjust(Ps, q, pi, 0.5)*w, 'bbse_w05': adjust(Ps, q, pi)*w**0.5}
                key = 'noshift' if t == 0 else 'shift'
                for r, M in rules.items(): res.setdefault((key, r), []).append(macro_f1(Ys, L[M.argmax(1)]))
    out = {f'{k}|{r}': round(float(np.mean(v)), 4) for (k, r), v in res.items()}
    print(json.dumps(dict(models=models, **out)))
    open(f'{R}/honest.jsonl', 'a').write(json.dumps(dict(models=models, bbse_eval=out))+'\n')
