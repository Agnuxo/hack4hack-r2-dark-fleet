# Realism score of a fleet-shift model: importance-weighted median |log quartile ratio| per vessel type between two feature
# files (e.g. Arabian sim transformed to Bengal scale vs real Bengal). Lower = closer. Clean-room, MIT.
import os, sys, numpy as np, pandas as pd
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2')
FRAG = set(open(f'{R}/src/fragile.txt').read().split())
imp = pd.read_csv(f'{R}/oof/N1_G2_bbn_imp.csv', index_col=0).iloc[:, 0]; imp = imp / imp.sum()
def score(A, B, top=80):
    cols = [c for c in imp.index[:top] if c in A and c in B and c not in FRAG and pd.api.types.is_numeric_dtype(A[c])]
    out = {}
    for c in cols:
        rs = []
        for t, ga in A.groupby('vessel_type'):
            gb = B[B.vessel_type == t]
            if len(gb) < 200 or len(ga) < 200: continue
            qa = ga[c].quantile([.25,.5,.75]).values; qb = gb[c].quantile([.25,.5,.75]).values
            m = (np.abs(qa) > 1e-9) & (np.abs(qb) > 1e-9)
            if m.any(): rs.append(np.median(np.abs(np.log(np.abs(qb[m]/qa[m])))))
        if rs: out[c] = np.median(rs)
    s = pd.Series(out); w = imp[s.index]
    return float((s*w).sum()/w.sum()), s.sort_values(ascending=False).head(12).round(3).to_dict()
for pair in sys.argv[1:]:
    a, b = pair.split(':')
    sc, worst = score(pd.read_parquet(f'{R}/feats/{a}.parquet'), pd.read_parquet(f'{R}/feats/{b}.parquet'))
    print(f'{a} vs {b}: {sc:.4f}', worst, flush=True)
