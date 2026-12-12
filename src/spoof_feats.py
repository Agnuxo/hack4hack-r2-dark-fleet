import os
# Windowed consistency features for gps_spoofing / identity_swap (clean-room, MIT). usage: spoof_feats.py {train|test|unlabelled|train_sim1..3}
import numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import features as F
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); name = sys.argv[1]
p = F.load('unlabelled' if name == 'unl' else name.split('_')[0])
if 'sim' in name: p = F.poisson_resample(p, int(name[-1]))
sid = p.ship_id.values; new = np.r_[True, sid[1:] != sid[:-1]]
prev = lambda a: np.r_[a[:1], a[:-1]]
dt = np.r_[0, np.diff(p.ts.values)]/3600.0; dt[new] = np.nan
lat, lon = p.lat.values, p.lon.values
dy = (lat-prev(lat))*111; dx = (lon-prev(lon))*111*np.cos(np.radians(lat))
dist = np.hypot(dx, dy); dist[new] = np.nan
imp = dist/1.852/np.maximum(dt, 1/30)
brg = np.degrees(np.arctan2(dx, dy)) % 360; cog = p.cog.values
bd = F.angdiff(brg, cog); bd[new] = np.nan
res = imp - p.sog.values; ratio = np.log((imp+1)/(p.sog.values+1))
d = pd.DataFrame({'s': sid, 'res': res, 'ratio': ratio, 'bd': bd, 'dsog': np.abs(np.r_[0, np.diff(p.sog.values)]), 'hd': F.angdiff(p.heading.where(p.heading != 511).values.astype(float), cog),
                  'dd': np.abs(np.r_[0, np.diff(p.depth_m.values)]), 'dsh': np.r_[0, np.diff(p.dist_shore_km.values)]})
d.loc[new, ['dsog', 'dd', 'dsh']] = np.nan
out = {}
g = d.groupby('s')
for c in ['res', 'ratio', 'bd']:
    for w in (6, 15):
        r = g[c].rolling(w, min_periods=w//2).median().reset_index(level=0, drop=True)
        a = r.groupby(d.s).agg(['max', 'min', 'std'])
        for k in a: out[f'sp_{c}{w}_{k}'] = a[k]
        out[f'sp_{c}{w}_range'] = a['max'] - a['min']
for c in ['dsog', 'hd', 'dd']:
    r = g[c].rolling(10, min_periods=5).mean().reset_index(level=0, drop=True); a = r.groupby(d.s).agg(['max', 'std']); out[f'sp_{c}_max'] = a['max']; out[f'sp_{c}_std'] = a['std']
# position residual vs dead-reckoning from sog/cog over 10-ping blocks: displacement reported vs integrated
dr_x = np.where(new, 0, p.sog.values*np.sin(np.radians(cog))*np.nan_to_num(dt)*1.852); dr_y = np.where(new, 0, p.sog.values*np.cos(np.radians(cog))*np.nan_to_num(dt)*1.852)
e = pd.DataFrame({'s': sid, 'ex': np.nan_to_num(dx)-dr_x, 'ey': np.nan_to_num(dy)-dr_y})
cs = e.groupby('s')[['ex', 'ey']].cumsum(); k = np.hypot(cs.ex, cs.ey); out['sp_dr_end'] = k.groupby(e.s).last(); out['sp_dr_max'] = k.groupby(e.s).max()
dk = np.hypot(e.ex.rolling(20, min_periods=10).sum(), e.ey.rolling(20, min_periods=10).sum()); out['sp_dr20_max'] = dk.groupby(e.s).max()
f = pd.DataFrame(out); f.to_parquet(f'{R}/feats/sp_{name}.parquet'); print(name, f.shape)
