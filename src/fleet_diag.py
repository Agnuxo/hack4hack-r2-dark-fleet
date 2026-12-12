# Diagnostic: per-vessel-type median ratios Bengal(unl/test) vs Arabian (sim1, Bengal-like sampling). Clean-room, MIT.
import os, numpy as np, pandas as pd, sys
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2')
a = pd.read_parquet(f'{R}/feats/train_sim1.parquet'); b = pd.read_parquet(f'{R}/feats/{sys.argv[1] if len(sys.argv)>1 else "unl"}.parquet')
frag = open(f'{R}/src/fragile.txt').read().split()
num = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c]) and c not in ('set',)]
rows = []
for c in num:
    rs = []; ws = []
    for t, ga in a.groupby('vessel_type'):
        gb = b[b.vessel_type == t]
        if len(gb) < 100 or len(ga) < 100: continue
        qa = ga[c].quantile([.25,.5,.75]).values; qb = gb[c].quantile([.25,.5,.75]).values
        if np.all(np.abs(qa) > 1e-9): rs.append(np.median(qb/qa)); ws.append(t)
    if rs: rows.append((c, np.round(np.median(rs),3), np.round(np.min(rs),3), np.round(np.max(rs),3), c in frag))
df = pd.DataFrame(rows, columns=['feat','med_ratio','min','max','fragile']).set_index('feat')
df['dev'] = (np.log(df.med_ratio.clip(1e-3))).abs()
pd.set_option('display.width', 200); print(df.sort_values('dev', ascending=False).head(90).to_string())
print(a.vessel_type.value_counts().to_dict()); print(b.vessel_type.value_counts().to_dict())
