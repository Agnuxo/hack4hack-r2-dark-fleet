import os
# Sampling-robust trajectory-shape features on a regular 30-min grid (clean-room, MIT). usage: geo_feats.py NAME
import numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import features as F
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); name = sys.argv[1]
p = F.load('unlabelled' if name == 'unl' else name.split('_')[0])
if 'sim' in name: p = F.poisson_resample(p, int(name[-1]))
p['tb'] = p.ts // 1800
b = p.groupby(['ship_id', 'tb']).agg(lat=('lat', 'median'), lon=('lon', 'median'), sog=('sog', 'median'), night=('is_night', 'mean')).reset_index()
b['x'] = b.lon*111*np.cos(np.radians(b.lat)); b['y'] = b.lat*111
out = []
for s, g in b.groupby('ship_id', sort=False):
    x, y, t = g.x.values, g.y.values, g.tb.values
    r = {'ship_id': s}
    if len(x) < 6:
        out.append(r); continue
    xy = np.c_[x-x.mean(), y-y.mean()]; cov = np.cov(xy.T); ev, evec = np.linalg.eigh(cov)
    r['g_aniso'] = np.sqrt(ev[1]/max(ev[0], 1e-6)); r['g_major_km'] = 2*np.sqrt(max(ev[1], 0))
    proj = xy @ evec[:, 1]; dt = np.diff(t); v = np.diff(proj)/np.maximum(dt, 1)
    ok = (dt <= 2) & (np.abs(v) > 0.5)
    sg = np.sign(v[ok]); r['g_reversals'] = int((sg[1:] != sg[:-1]).sum()) if ok.sum() > 1 else 0
    r['g_rev_per_h'] = r['g_reversals']/max((t[-1]-t[0])/2, 1)
    vx, vy = np.diff(x)/np.maximum(dt, 1), np.diff(y)/np.maximum(dt, 1); hd = np.degrees(np.arctan2(vx, vy)); spd = np.hypot(vx, vy)
    mv = (dt <= 2) & (spd > 1.5)
    if mv.sum() > 3:
        h = hd[mv]; dh = np.abs((np.diff(h)+180) % 360 - 180)
        r['g_dh_mean'] = dh.mean(); r['g_dh_big'] = (dh > 120).mean(); r['g_dh_small'] = (dh < 15).mean()
        runs = np.diff(np.flatnonzero(np.r_[True, dh > 30, True])); r['g_leg_max'] = runs.max(); r['g_leg_mean'] = runs.mean()
        r['g_spd_cv'] = spd[mv].std()/max(spd[mv].mean(), 1e-3)
    if len(x) >= 5:
        d4 = np.hypot(x[4:]-x[:-4], y[4:]-y[:-4]); r['g_loiter_sh'] = (d4 < 2).mean(); r['g_slowmove_sh'] = ((d4 > 2) & (d4 < 15)).mean()
    n = g.night.values > 0.5; s_ = g.sog.values
    if n.any() and (~n).any(): r['g_night_minus_day_sog'] = s_[n].mean() - s_[~n].mean()
    cx, cy = (x//2).astype(int), (y//2).astype(int); key = cx*100000 + cy
    order = np.argsort(key, kind='stable'); ks = key[order]; ix = np.arange(len(key))[order]
    brk = np.r_[False, ks[1:] == ks[:-1]] & np.r_[False, np.diff(ix) > 2]
    r['g_revisit'] = int(brk.sum())
    out.append(r)
f = pd.DataFrame(out).set_index('ship_id'); f.to_parquet(f'{R}/feats/geo_{name}.parquet'); print(name, f.shape, flush=True)
