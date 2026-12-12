import os
# Sequence tensors per ship for the 1D-CNN (clean-room, MIT). usage: seq_prep.py {train_sim1|train_sim2|train_sim3|test|unl}
import numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import features as F
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); L = 256
name = sys.argv[1]
if name.startswith('train'):
    p = F.load('train'); region = 'AS'
    if 'sim' in name: p = F.poisson_resample(p, int(name[-1]))
    ids = pd.read_parquet(f'{R}/feats/train.parquet', columns=['n']).index
else:
    p = F.load('test' if name == 'test' else 'unlabelled'); region = 'BB'
    ids = pd.read_parquet(f'{R}/feats/{name}.parquet', columns=['n']).index
p = F.ping_level(p, region)
sid = p.ship_id.values; new = np.r_[True, sid[1:] != sid[:-1]]
dt = np.r_[0, np.diff(p.ts.values)]/3600.0; dt[new] = 0
lat0 = p.groupby('ship_id').lat.transform('first').values; lon0 = p.groupby('ship_id').lon.transform('first').values
dy = (p.lat.values-lat0)*111; dx = (p.lon.values-lon0)*111*np.cos(np.radians(p.lat.values))
if region == 'BB': dx = -dx   # mirror so 'offshore' has the same sign in both seas
step = F.hav(p.lat.values, p.lon.values, np.r_[p.lat.values[:1], p.lat.values[:-1]], np.r_[p.lon.values[:1], p.lon.values[:-1]]); step[new] = 0
imp = np.clip(step/1.852/np.maximum(dt, 1/30), 0, 40)
c = np.radians(p.cog.values); hd = p.heading.values.astype(float); hdv = hd != 511
hc = np.where(hdv, np.cos(np.radians(hd) - c), 1.0)
cur = np.cos(c - np.radians(p.current_dir.values))
ch = [np.log1p(dt*60)/4, p.sog.values/10, np.sin(c), np.cos(c), hc, hdv*1.0, imp/10, dx/100, dy/100,
      np.log1p(p.dist_shore_km.values)/5, np.log1p(p.depth_m.clip(0).values)/8, (p.receiver.values == 'T')*1.0, (p.rssi.values+90)/20,
      p.current_speed.values, cur, p.is_night.values*1.0, (p.draught.values - p.groupby('ship_id').draught.transform('first').values),
      p.in_mpa.values*1.0, np.log1p(p.d_fish.values)/5, np.log1p(p.d_anch.values)/5, (p.rot.values != -128)*1.0]
for k in [0, 1, 2, 5, 7, 8]: ch.append((p.nav_status.values == k)*1.0)
X = np.stack(ch, 1).astype(np.float32); X = np.nan_to_num(X)
pos = p.groupby('ship_id').cumcount().values; n = p.groupby('ship_id').ship_id.transform('size').values
# keep up to L pings: if longer, subsample evenly
keep = (n <= L) | (np.floor(pos*L/n) != np.floor((pos-1)*L/n))
X, sid2, pos2 = X[keep], sid[keep], pos[keep]
order = pd.Index(ids); row = order.get_indexer(sid2)
slot = pd.Series(np.ones(len(sid2))).groupby(sid2).cumsum().values.astype(int) - 1
ok = (row >= 0) & (slot < L)
out = np.zeros((len(ids), L, X.shape[1]), np.float16); out[row[ok], slot[ok]] = X[ok]
mask = np.zeros((len(ids), L), bool); mask[row[ok], slot[ok]] = True
np.save(f'{R}/seq/{name}_X.npy', out); np.save(f'{R}/seq/{name}_M.npy', mask); print(name, out.shape, mask.sum(1).mean())
