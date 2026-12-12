import os
# Dark Fleet R2 - feature builder. Clean-room code by Francisco Angulo de Lafuente's factory (Grok Bot). MIT licence.
import numpy as np, pandas as pd, sys, time
from matplotlib.path import Path
D = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2') + '/data'
OUT = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2') + '/feats'
COLS = ['ship_id','ts','lat','lon','sog','cog','heading','rot','nav_status','draught','msg_type','receiver','rssi',
        'ais_class','dim_bow','dim_stern','destination','wind_speed','wave_height','current_speed','current_dir',
        'depth_m','dist_shore_km','is_night','firmware']

def hav(lat1, lon1, lat2, lon2):
    r = np.pi/180
    a = np.sin((lat2-lat1)*r/2)**2 + np.cos(lat1*r)*np.cos(lat2*r)*np.sin((lon2-lon1)*r/2)**2
    return 2*6371*np.arcsin(np.sqrt(np.clip(a, 0, 1)))  # km

def to_sec(s):
    return (pd.to_datetime(s) - pd.Timestamp('1970-01-01')).dt.total_seconds()

def angdiff(a, b):
    d = np.abs(a-b) % 360
    return np.minimum(d, 360-d)

def load(name):
    p = pd.read_parquet(f'{D}/{name}_pings.parquet', columns=COLS)
    p = p.drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts']).reset_index(drop=True)
    return p

def ping_level(p, region):
    ports = pd.read_csv(f'{D}/ports.csv'); ports = ports[ports.region == region]
    lat, lon = p.lat.values, p.lon.values
    for kind, sub in [('com', ports[ports.kind=='commercial']), ('fish', ports[ports.kind=='fishing']), ('anch', ports[ports.kind=='offshore_anchorage'])]:
        dm = np.full(len(p), np.inf)
        for _, r in sub.iterrows():
            dm = np.minimum(dm, hav(lat, lon, r.lat, r.lon))
        p['d_'+kind] = dm
    # distance to declared destination
    pl = ports.set_index('port_id')
    dl = p.destination.map(pl.lat); dn = p.destination.map(pl.lon)
    p['d_dest'] = hav(lat, lon, dl.values, dn.values)
    p['dest_valid'] = dl.notna().astype(np.int8)
    # protected zones
    z = pd.read_csv(f'{D}/protected_zones.csv'); z = z[z.region == region]
    inz = np.zeros(len(p), bool)
    pts = np.c_[lon, lat]
    for zid, g in z.groupby('zone_id'):
        g = g.sort_values('vertex'); path = Path(np.c_[g.lon.values, g.lat.values])
        bb = (lon >= g.lon.min()) & (lon <= g.lon.max()) & (lat >= g.lat.min()) & (lat <= g.lat.max())
        idx = np.where(bb)[0]
        if len(idx): inz[idx[path.contains_points(pts[idx])]] = True
    p['in_mpa'] = inz.astype(np.int8)
    dz = np.full(len(p), np.inf)
    for zid, g in z.groupby('zone_id'):
        cl, cn = g.lat.mean(), g.lon.mean(); rad = hav(cl, cn, g.lat.values, g.lon.values).mean()
        dz = np.minimum(dz, hav(lat, lon, cl, cn)/rad)
    p['d_mpa'] = dz
    # coastline proxy: median lon of near-shore pings per 0.25 deg lat; inland offset (km, positive = on land side)
    sgn = 1.0 if region == 'AS' else -1.0   # AS: land is east (higher lon); BB: land is west
    near = (p.dist_shore_km > 0.05) & (p.dist_shore_km < 3)
    lb = np.round(lat*4)/4
    coast = pd.Series(lon[near.values]).groupby(lb[near.values]).median()
    coast = coast.reindex(np.arange(coast.index.min(), coast.index.max()+.01, .25).round(2)).interpolate().ffill().bfill()
    cl = pd.Series(lb).round(2).map(coast).values
    cl = np.where(np.isnan(cl), np.where(lat < coast.index.min(), coast.iloc[0], coast.iloc[-1]), cl)
    p['inland_km'] = sgn*(lon - cl)*111*np.cos(np.radians(lat))
    lo0 = 60.0 if region == 'AS' else 80.0
    p['outbox'] = ((lat < 8) | (lat > 24) | (lon < lo0) | (lon > lo0+14)).astype(np.int8)
    # sectors
    s = pd.read_csv(f'{D}/sectors.csv'); s = s[s.region == region]
    sec = np.full(len(p), '', dtype=object)
    for _, r in s.iterrows():
        m = (lat >= r.lat_min) & (lat < r.lat_max) & (lon >= r.lon_min) & (lon < r.lon_max)
        sec[m] = r.sector_id
    p['sector'] = sec
    return p

def licence_flags(p):
    li = pd.read_csv(f'{D}/licences.csv', parse_dates=['valid_from','valid_to'])
    li['f'] = to_sec(li.valid_from); li['t'] = to_sec(li.valid_to) + 86400
    out = {}
    key = p[['ship_id','sector','ts']].copy(); key['i'] = np.arange(len(p))
    m = key.merge(li[['ship_id','sector_id','gear','f','t']], left_on=['ship_id','sector'], right_on=['ship_id','sector_id'], how='inner')
    m = m[(m.ts >= m.f) & (m.ts < m.t)]
    anyv = np.zeros(len(p), np.int8); anyv[m.i.unique()] = 1
    p['lic_any'] = anyv
    for gname in ['trawl','longline','purse_seine']:
        a = np.zeros(len(p), np.int8); a[m.i[m.gear==gname].unique()] = 1; p['lic_'+gname] = a
    # sector licence regardless of date
    m2 = key.merge(li[['ship_id','sector_id']].drop_duplicates(), left_on=['ship_id','sector'], right_on=['ship_id','sector_id'], how='inner')
    a = np.zeros(len(p), np.int8); a[m2.i.unique()] = 1; p['lic_sec_anydate'] = a
    return p

def ship_agg(p):
    t0 = time.time()
    sid = p.ship_id.values
    new = np.r_[True, sid[1:] != sid[:-1]]
    dt = np.r_[0, np.diff(p.ts.values)].astype(float); dt[new] = np.nan
    dist = hav(p.lat.values, np.r_[p.lon.values], np.r_[p.lat.values[:1], p.lat.values[:-1]], np.r_[p.lon.values[:1], p.lon.values[:-1]]); dist[new] = np.nan
    p['dt_h'] = dt/3600; p['step_km'] = dist
    p['imp_kn'] = dist/1.852/np.maximum(p.dt_h, 1/60)
    p['imp_ratio'] = (p.imp_kn+0.5)/(p.sog+0.5)
    dcog = angdiff(p.cog.values, np.r_[p.cog.values[:1], p.cog.values[:-1]]); dcog[new] = np.nan
    p['dcog'] = dcog; p['turn_rate'] = dcog/np.maximum(p.dt_h*60, 1)  # deg/min
    hd = p.heading.where(p.heading != 511).astype(float)
    p['hd_cog'] = angdiff(hd.values, p.cog.values)
    p['cur_align'] = np.cos((p.cog.values - p.current_dir.values)*np.pi/180)
    p['sog_cur'] = p.sog - p.current_speed
    p['rot_na'] = (p.rot == -128).astype(np.int8)
    p['rotv'] = p.rot.where(p.rot != -128).abs()
    p['isT'] = (p.receiver == 'T').astype(np.int8)
    p['slow'] = (p.sog < 1).astype(np.int8); p['mid'] = ((p.sog >= 1) & (p.sog < 5)).astype(np.int8); p['fast'] = (p.sog >= 8).astype(np.int8)
    for k in [0,1,2,5,7,8,15]: p[f'ns{k}'] = (p.nav_status == k).astype(np.int8)
    p['gap1'] = (p.dt_h > 1).astype(np.int8); p['gap3'] = (p.dt_h > 3).astype(np.int8); p['gap6'] = (p.dt_h > 6).astype(np.int8)
    p['jump'] = ((p.imp_kn > 30) & (p.step_km > 5)).astype(np.int8)
    p['fishing_like'] = ((p.sog < 5) & (p.sector != '')).astype(np.int8)
    for c in ['lic_any','lic_trawl','lic_longline','lic_purse_seine','lic_sec_anydate']:
        p['nolic_'+c] = ((1-p[c]) * p.fishing_like).astype(np.int8)
    insec = (p.sector != '').astype(np.int8); p['insec'] = insec
    p['L_none'] = insec*(1-p.lic_any); p['L_nosec'] = insec*(1-p.lic_sec_anydate); p['L_datebad'] = insec*p.lic_sec_anydate*(1-p.lic_any)
    for gname in ['trawl','longline','purse_seine']: p['L_'+gname] = insec*p['lic_'+gname]
    p['L_none_fast'] = p.L_none*(p.sog >= 5)
    p['uturn'] = (p.dcog > 150).astype(np.int8); p['turn90'] = ((p.dcog > 60) & (p.dcog <= 150)).astype(np.int8)
    p['land'] = (p.dist_shore_km <= 0.05).astype(np.int8)
    p['hdmis'] = (p.hd_cog > 30).astype(np.int8)
    p['drift_like'] = ((p.sog < 2) & (p.cur_align > 0.8) & ((p.sog - p.current_speed).abs() < 0.5)).astype(np.int8)
    sb = np.digitize(p.sog.values, [0.3, 1, 2, 3, 4, 5, 6, 8, 10, 12])
    for k in range(11): p[f'sb{k}'] = (sb == k).astype(np.int8)
    st = np.digitize(p.sog.values, [1, 5]); p['state'] = st
    p['mpa_slow'] = (p.in_mpa * (p.sog < 5)).astype(np.int8)
    p['T_far'] = (p.isT * (p.dist_shore_km > 60)).astype(np.int8)
    p['S_near'] = ((1-p.isT) * (p.dist_shore_km < 30)).astype(np.int8)
    p['night_dark'] = 0
    g = p.groupby('ship_id', sort=True)
    f = pd.DataFrame(index=g.size().index)
    f['n'] = g.size(); f['dur_h'] = (g.ts.max()-g.ts.min())/3600; f['rate'] = f.n/np.maximum(f.dur_h, .1)
    f['t_start'] = g.ts.min()
    num = ['sog','imp_kn','imp_ratio','dcog','turn_rate','hd_cog','cur_align','sog_cur','rotv','dt_h','step_km','draught','rssi',
           'wind_speed','wave_height','current_speed','depth_m','dist_shore_km','d_com','d_fish','d_anch','d_dest','d_mpa','inland_km','lat']
    ag = g[num].agg(['mean','std','min','max','median'])
    ag.columns = [a+'_'+b for a,b in ag.columns]; f = f.join(ag)
    for c in ['sog','turn_rate','dt_h','imp_ratio','dist_shore_km','hd_cog']:
        q = g[c].quantile([.1,.25,.75,.9]).unstack(); q.columns = [f'{c}_q{int(x*100)}' for x in q.columns]; f = f.join(q)
    shares = ['isT','slow','mid','fast','ns0','ns1','ns2','ns5','ns7','ns8','ns15','rot_na','in_mpa','mpa_slow','fishing_like','lic_any',
              'nolic_lic_any','nolic_lic_trawl','nolic_lic_longline','nolic_lic_purse_seine','nolic_lic_sec_anydate','T_far','S_near','is_night','dest_valid','insec','L_none','L_nosec','L_datebad','L_trawl','L_longline','L_purse_seine','L_none_fast','uturn','turn90','land','hdmis','drift_like','outbox']+[f'sb{k}' for k in range(11)]
    f = f.join(g[shares].mean().add_suffix('_sh'))
    cnts = [
            'gap1','gap3','gap6','jump','in_mpa','mpa_slow','nolic_lic_any','L_none','L_datebad','uturn','turn90','land','hdmis','drift_like']+[f'sb{k}' for k in range(11)]
    f = f.join(g[cnts].sum().add_suffix('_cnt'))
    f['gap_time_sh'] = g.dt_h.apply(lambda s: s[s > 1].sum()) / np.maximum(f.dur_h, .1)
    for c in ['dim_bow','dim_stern','draught','firmware','ais_class','msg_type','destination','nav_status','sector']:
        f['nu_'+c] = g[c].nunique()
    f['dim_bow_first'] = g.dim_bow.first(); f['dim_stern_first'] = g.dim_stern.first()
    f['draught_delta'] = g.draught.last() - g.draught.first()
    f['class_B'] = (g.ais_class.first() == 'B').astype(int)
    f['msg18_sh'] = g.msg_type.apply(lambda s: (s == 18).mean())
    f['fw'] = g.firmware.first()
    # displacement / straightness / radius of gyration
    f['disp_km'] = hav(g.lat.first(), g.lon.first(), g.lat.last(), g.lon.last())
    f['path_km'] = g.step_km.sum(); f['straight'] = f.disp_km/np.maximum(f.path_km, .01)
    clat = g.lat.transform('mean'); clon = g.lon.transform('mean')
    p['rg'] = hav(p.lat, p.lon, clat, clon)
    f['rgyr'] = p.groupby('ship_id').rg.mean(); f['rgyr_max'] = p.groupby('ship_id').rg.max()
    # signal: rssi vs shore distance correlation for T pings
    pt = p[p.isT == 1]
    f['rssi_T_mean'] = pt.groupby('ship_id').rssi.mean(); f['shore_T_mean'] = pt.groupby('ship_id').dist_shore_km.mean()
    f['rssi_shore_corr'] = p.groupby('ship_id')[['rssi','dist_shore_km']].corr().xs('rssi', level=1)['dist_shore_km']
    # first-half vs second-half differences (identity swap / behaviour change)
    rk = g.cumcount() / g.ship_id.transform('size')
    p['h2'] = (rk >= .5).astype(np.int8)
    hh = p.groupby(['ship_id','h2'])[['sog','draught','rssi','dim_bow','isT','msg_type','dist_shore_km']].mean().unstack()
    for c in ['sog','draught','rssi','dim_bow','isT','msg_type','dist_shore_km']:
        f['h_diff_'+c] = (hh[(c,1)] - hh[(c,0)]).abs()
    # gap context: shore distance & sog before biggest gap; displacement across gaps
    gp = p[p.gap3 == 1]
    f['gap_disp_mean'] = gp.groupby('ship_id').step_km.mean(); f['gap_shore_mean'] = gp.groupby('ship_id').dist_shore_km.mean()
    f['gap_imp_mean'] = gp.groupby('ship_id').imp_kn.mean()
    # phase / run-length features on speed state
    chg = (p.state.values != np.r_[-1, p.state.values[:-1]]) | new
    p['run'] = np.cumsum(chg)
    rl = p.groupby(['ship_id','run']).agg(state=('state','first'), h=('dt_h', lambda s: s.iloc[1:].sum()))
    f['n_runs'] = rl.groupby('ship_id').size()
    for k in range(3):
        rk_ = rl[rl.state == k].groupby('ship_id').h
        f[f'run{k}_max_h'] = rk_.max(); f[f'run{k}_n'] = rk_.size()
    f = f.fillna({c: 0 for c in f.columns if c.startswith('run') and c.endswith('_n')})
    # sog autocorrelation (lag1) and night/day speed difference
    sp = p.sog.values; lag = np.r_[np.nan, sp[:-1]]; lag[new] = np.nan; p['sog_lag'] = lag
    f['sog_ac1'] = p.groupby('ship_id')[['sog','sog_lag']].corr().xs('sog', level=1)['sog_lag']
    nd = p.groupby(['ship_id','is_night']).sog.mean().unstack(); f['night_day_sog'] = nd.get(1) - nd.get(0)
    f['dt_cv'] = f.dt_h_std/np.maximum(f.dt_h_mean, 1e-3)
    print('agg', time.time()-t0, flush=True)
    return f

def interactions(p, ships_types, bin_s=1800, thr_km=5.0):
    """co-location over time bins: closest approach & contact durations at several radii (per-ship features)."""
    t0 = time.time()
    p = p[['ship_id','ts','lat','lon','sog']].copy()
    p['tb'] = p.ts // bin_s
    b = p.groupby(['ship_id','tb'], sort=False).agg(lat=('lat','mean'), lon=('lon','mean'), sog=('sog','mean')).reset_index()
    cell = thr_km/111*1.01
    b['cx'] = np.floor(b.lon/cell).astype(np.int64); b['cy'] = np.floor(b.lat/cell).astype(np.int64)
    pairs = []
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            o = b.copy(); o['cx'] += dx; o['cy'] += dy
            m = b.merge(o, on=['tb','cx','cy'], suffixes=('','_o'))
            m = m[m.ship_id != m.ship_id_o]
            m['d'] = hav(m.lat, m.lon, m.lat_o, m.lon_o)
            pairs.append(m.loc[m.d < thr_km, ['ship_id','ship_id_o','tb','sog','sog_o','d']])
    pr = pd.concat(pairs).drop_duplicates(['ship_id','ship_id_o','tb'])
    pr['c1'] = pr.d < 1; pr['c2'] = pr.d < 2.5
    pr['both_slow'] = (pr.sog < 2) & (pr.sog_o < 2) & pr.c2
    pr['tow'] = (pr.sog >= 2) & (pr.sog < 6) & (pr.sog_o >= 2) & (pr.sog_o < 6) & pr.c2
    pp = pr.groupby(['ship_id','ship_id_o']).agg(nb=('tb','size'), n1=('c1','sum'), n2=('c2','sum'), dmin=('d','min'), slow=('both_slow','sum'),
            tow=('tow','sum'), sog=('sog','mean'), sog_o=('sog_o','mean')).reset_index()
    pp['ptype'] = pp.ship_id_o.map(ships_types)
    # number of distinct ships around per bin (crowding) to discount ports/fishing grounds
    crowd = pr[pr.c2].groupby(['ship_id','tb']).size().groupby('ship_id').mean()
    g = pp.groupby('ship_id')
    f = pd.DataFrame({'ix_npart5': g.size(), 'ix_npart1': g.n1.apply(lambda s: (s > 0).sum()), 'ix_dmin': g.dmin.min(),
                      'ix_max_n1': g.n1.max(), 'ix_max_n2': g.n2.max(), 'ix_max_nb': g.nb.max(), 'ix_max_slow': g.slow.max(), 'ix_max_tow': g.tow.max()})
    f['ix_crowd'] = crowd
    pp['score'] = pp.n2*10 + pp.n1*5 + pp.nb
    top = pp.sort_values('score', ascending=False).drop_duplicates('ship_id').set_index('ship_id')
    f['ix_top_sog'] = top.sog; f['ix_top_sog_o'] = top.sog_o; f['ix_top_type'] = top.ptype; f['ix_top_n2'] = top.n2; f['ix_top_dmin'] = top.dmin
    for t in ['tanker','bunker','reefer','fishing','tug','cargo','research']:
        f['ix_n2_'+t] = pp[pp.ptype == t].groupby('ship_id').n2.max()
    f = f.fillna({c: 0 for c in f.columns if c.startswith('ix_n2_')})
    print('interactions', len(pr), time.time()-t0, flush=True)
    return f, top[['ship_id_o','n2']]

def static_feats(ids):
    v = pd.read_csv(f'{D}/vessels.csv').set_index('ship_id')
    f = v.reindex(ids)[['vessel_type','flag','length_m','gross_tonnage','year_built','owner_id','has_imo']].copy()
    own = v.groupby('owner_id').size(); f['owner_fleet'] = f.owner_id.map(own)
    rh = pd.read_csv(f'{D}/registry_history.csv', parse_dates=['date'])
    cnt = rh.groupby(['ship_id','field']).size().unstack(fill_value=0)
    f['n_flag_chg'] = cnt['flag'].reindex(ids).fillna(0).values; f['n_name_chg'] = cnt['name'].reindex(ids).fillna(0).values
    f['last_chg'] = to_sec(rh.groupby('ship_id').date.max()).reindex(ids).values
    f['n_chg_1y'] = rh[rh.date >= '2025-06-01'].groupby('ship_id').size().reindex(ids).fillna(0).values
    v2 = v[['owner_id']].join(cnt.add_prefix('c_')).fillna({'c_flag':0,'c_name':0})
    f['owner_flagchg_mean'] = f.owner_id.map(v2.groupby('owner_id').c_flag.mean())
    f['owner_tanker_sh'] = f.owner_id.map((v.vessel_type == 'tanker').groupby(v.owner_id).mean())
    pc = pd.read_csv(f'{D}/port_calls.csv', parse_dates=['arrival','departure'])
    pc['stay_h'] = (pc.departure-pc.arrival).dt.total_seconds()/3600
    gpc = pc.groupby('ship_id')
    f['pc_n'] = gpc.size().reindex(ids).fillna(0).values; f['pc_nport'] = gpc.port_id.nunique().reindex(ids).fillna(0).values
    f['pc_stay_mean'] = gpc.stay_h.mean().reindex(ids).values
    f['pc_last_dep'] = to_sec(gpc.departure.max()).reindex(ids).values
    f['pc_first_arr'] = to_sec(gpc.arrival.min()).reindex(ids).values
    f['pc_anch_sh'] = gpc.port_id.apply(lambda s: s.str.startswith('R').mean()).reindex(ids).values
    li = pd.read_csv(f'{D}/licences.csv')
    f['lic_n'] = li.groupby('ship_id').size().reindex(ids).fillna(0).values
    for gname in ['trawl','longline','purse_seine']:
        f['licn_'+gname] = li[li.gear==gname].groupby('ship_id').size().reindex(ids).fillna(0).values
    return f

def thin(p, seed, lo=0.5, hi=0.9):
    """Domain-shift simulation: Bengal reporting is sparser and more irregular (Poisson-like).
    Keep each ping with a per-ship probability q~U(lo,hi); always keep first/last ping."""
    rng = np.random.default_rng(seed)
    ships = p.ship_id.unique(); q = pd.Series(rng.uniform(lo, hi, len(ships)), index=ships)
    keep = rng.random(len(p)) < p.ship_id.map(q).values
    sid = p.ship_id.values
    keep |= np.r_[True, sid[1:] != sid[:-1]] | np.r_[sid[1:] != sid[:-1], True]
    return p[keep].reset_index(drop=True)

def poisson_resample(p, seed, k=1.6, fmin=1.05, fmax=1.6, gps_sd=0.0003):
    """Domain-shift simulator: re-time each Arabian track with irregular gamma(k) intervals (Bengal-like reporting),
    mean interval = ship mean interval x U(fmin,fmax); real gaps (>3x ship median) are preserved; values interpolated
    (circular for angles, nearest for discrete fields) + small GPS noise."""
    rng = np.random.default_rng(seed)
    p = p.sort_values(['ship_id','ts']).reset_index(drop=True)
    codes, ships = pd.factorize(p.ship_id)
    ts = p.ts.values.astype(np.float64)
    g = pd.DataFrame({'c': codes, 'ts': ts}).groupby('c').ts
    t0, t1 = g.min().values, g.max().values
    d = np.diff(ts); same = codes[1:] == codes[:-1]
    dd = pd.Series(np.where(same, d, np.nan)).groupby(codes[1:])
    mean_dt, med_dt = dd.mean().reindex(range(len(ships))).values, dd.median().reindex(range(len(ships))).values
    scale = mean_dt * rng.uniform(fmin, fmax, len(ships))
    nmax = int(np.ceil(((t1 - t0)/scale).max()*1.6)) + 5
    new_c, new_t = [], []
    for c in range(len(ships)):
        n = int((t1[c]-t0[c])/scale[c]*1.5) + 5
        tt = t0[c] + np.cumsum(90 + rng.gamma(k, max(scale[c]-90, 60)/k, n)); tt = np.r_[t0[c], tt[tt < t1[c]]]
        new_c.append(np.full(len(tt), c)); new_t.append(tt)
    nc = np.concatenate(new_c); nt = np.concatenate(new_t)
    key_o = codes*1e10 + ts; key_n = nc*1e10 + nt
    j = np.clip(np.searchsorted(key_o, key_n, side='right'), 1, len(ts)-1); i = j-1
    j = np.where(codes[j] != nc, i, j)
    span = ts[j]-ts[i]; w = np.where(span > 0, (nt-ts[i])/np.where(span > 0, span, 1), 0.0)
    ok = span <= 3*med_dt[nc] + 1   # drop points that fall inside real gaps
    nearest = np.where(w < 0.5, i, j)
    out = pd.DataFrame({'ship_id': ships[nc], 'ts': nt.astype(np.int64)})
    for c in ['lat','lon']:   # positions interpolated (keeps implied speed consistent); other fields snapped to nearest real ping (keeps their noise)
        v = p[c].values; out[c] = v[i] + w*(v[j]-v[i])
    for c in ['sog','draught','rssi','wind_speed','wave_height','current_speed','depth_m','dist_shore_km','cog','current_dir','heading','rot','nav_status','msg_type','receiver','ais_class','dim_bow','dim_stern','destination','is_night','firmware']:
        out[c] = p[c].values[nearest]
    out['lat'] += rng.normal(0, gps_sd, len(out)); out['lon'] += rng.normal(0, gps_sd, len(out))
    out = out[ok].reset_index(drop=True)
    return out[COLS]

# Bengal fleet normalisation: on the unlabelled+test Bengal data, per-vessel-type quantiles show a systematic scaling vs the
# Arabian Sea: speeds x0.83, length/antenna dims x0.80, gross tonnage x0.57 (see PLAN/PROCEDENCIA). BBNORM undoes it.
BB_SOG, BB_LEN, BB_GT = 0.83, 0.80, 0.57
MOTION_DIST = ['path_km','disp_km','rgyr','rgyr_max','step_km_mean','step_km_std','step_km_min','step_km_max','step_km_median',
               'imp_kn_mean','imp_kn_std','imp_kn_min','imp_kn_max','imp_kn_median','gap_disp_mean','gap_imp_mean']

# BBNORM v2 (10-12): the Bengal generator scales the *smooth* speed by 0.83 but keeps the reporting noise (residual around a
# rolling median: MAD 0.1 kn in both seas) and the stationary floor (sog<0.5 kn) unchanged; track extents shrink with speed.
SPREAD = ['d_com_std','d_fish_std','d_anch_std','d_dest_std','d_mpa_std','inland_km_std']

def sog_smooth(p):
    s = p.sog.values.astype(float); sid = p.ship_id.values; n = len(s); st = []
    for k in (-2, -1, 0, 1, 2):
        idx = np.clip(np.arange(n) + k, 0, n-1); x = s[idx].copy(); x[sid[idx] != sid] = np.nan; st.append(x)
    return np.nanmedian(np.vstack(st), 0)

def rescale_sog(p, factor, fish_cap=False):
    sm = sog_smooth(p); res = p.sog.values - sm
    ramp = np.clip((sm - 0.5)/1.5, 0, 1)
    if fish_cap:   # v3: Bengal fishing vessels keep Arabian transit speeds (>=6 kn); only their working speeds are scaled
        vt = p.ship_id.map(pd.read_csv(f'{D}/vessels.csv').set_index('ship_id').vessel_type).values
        lo, hi = (5.5, 6.0) if factor < 1 else (4.6, 5.0)
        ramp = np.where(vt == 'fishing', ramp * (1 - np.clip((sm - lo)/(hi - lo), 0, 1)), ramp)
    p['sog'] = np.clip(np.round(sm*(1 + (factor-1)*ramp) + res, 1), 0, None)
    return p

def build(name, region, thin_seed=None, sim_seed=None, bbnorm=False, fleet=False, v2=False, v3=False):
    t0 = time.time()
    p = load(name)
    rt1 = v2 == 'rt1'
    if v2 == 'rt':   # round trip (proxy): Arabian -> Bengal scale -> BBNORM v3 back, all at ping level
        p = rescale_sog(p, BB_SOG, fish_cap=True); p = rescale_sog(p, 1/BB_SOG, fish_cap=True); v2 = False
    if rt1:          # proxy for BBNORM v1 on a v3-like Bengal: forward v3, inverse v1 (all speeds /0.83, spreads not restored)
        p = rescale_sog(p, BB_SOG, fish_cap=True); p['sog'] = p.sog / BB_SOG; v2 = False
    if v2:   # smooth-speed rescaling only (fleet: Arabian -> Bengal scale; bbnorm: Bengal -> Arabian scale)
        p = rescale_sog(p, BB_SOG if fleet else 1/BB_SOG, fish_cap=v3)
        p['dim_bow'] = p.dim_bow * (BB_LEN if fleet else 1/BB_LEN); p['dim_stern'] = p.dim_stern * (BB_LEN if fleet else 1/BB_LEN)
        fleet_f, bbn_f = fleet, bbnorm; fleet = bbnorm = False
    else:
        fleet_f = bbn_f = False
    if fleet:   # forward simulation of the Bengal fleet on Arabian tracks (validation of BBNORM)
        p['sog'] = p.sog * BB_SOG; p['dim_bow'] = p.dim_bow * BB_LEN; p['dim_stern'] = p.dim_stern * BB_LEN
    if bbnorm:
        p['sog'] = p.sog / BB_SOG; p['dim_bow'] = p.dim_bow / BB_LEN; p['dim_stern'] = p.dim_stern / BB_LEN
    if thin_seed is not None:
        p = thin(p, thin_seed)
    if sim_seed is not None:
        p = poisson_resample(p, sim_seed); print('sim pings', len(p), flush=True)
    p = ping_level(p, region); print(name, 'ping_level', time.time()-t0, flush=True)
    p = licence_flags(p); print(name, 'lic', time.time()-t0, flush=True)
    f = ship_agg(p)
    st = static_feats(f.index)
    f = f.join(st)
    if fleet:
        f['length_m'] = f.length_m * BB_LEN; f['gross_tonnage'] = f.gross_tonnage * BB_GT
        for c in MOTION_DIST:
            if c in f: f[c] = f[c] * BB_SOG
    if bbnorm:
        f['length_m'] = f.length_m / BB_LEN; f['gross_tonnage'] = f.gross_tonnage / BB_GT
        for c in MOTION_DIST:
            if c in f: f[c] = f[c] / BB_SOG
    if rt1:
        for c in SPREAD:
            if c in f: f[c] = f[c] * BB_SOG
    if fleet_f or bbn_f:
        e = 1 if fleet_f else -1
        f['length_m'] = f.length_m * BB_LEN**e; f['gross_tonnage'] = f.gross_tonnage * BB_GT**e
        for c in MOTION_DIST + SPREAD:
            if c in f: f[c] = f[c] * BB_SOG**e
    f['age'] = 2026 - f.year_built
    f['since_chg_d'] = (f.t_start - f.last_chg)/86400
    f['since_port_h'] = (f.t_start - f.pc_last_dep)/3600
    f['pc_first_arr'] = (f.t_start - f.pc_first_arr)/86400
    f = f.drop(columns=['last_chg','pc_last_dep'])
    return f, p

if __name__ == '__main__':
    v = pd.read_csv(f'{D}/vessels.csv').set_index('ship_id').vessel_type
    if len(sys.argv) > 1 and sys.argv[1] == 'thin':
        for sd in [int(x) for x in sys.argv[2:]]:
            ftr, ptr = build('train', 'AS', thin_seed=sd)
            ix, top = interactions(ptr, v); ftr = ftr.join(ix); del ptr
            ftr['set'] = 'train'; ftr.to_parquet(f'{OUT}/train_thin{sd}.parquet'); print('thin done', sd, flush=True)
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'fleet':
        for sd in ([int(x) for x in sys.argv[2:]] or [3]):   # seeds 1,2 = training sets at Bengal fleet scale (reverse direction)
            ftr, ptr = build('train', 'AS', sim_seed=sd, fleet=True); ix, top = interactions(ptr, v); ftr = ftr.join(ix); del ptr
            ftr['set'] = 'train'; ftr.to_parquet(f'{OUT}/train_sim{sd}_fleet.parquet'); print('fleet done', sd, flush=True)
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] in ('fleet2', 'fleet3'):
        v3 = sys.argv[1] == 'fleet3'; tag = sys.argv[1]
        for sd in ([int(x) for x in sys.argv[2:]] or [3]):
            ftr, ptr = build('train', 'AS', sim_seed=sd, fleet=True, v2=True, v3=v3); ix, top = interactions(ptr, v); ftr = ftr.join(ix); del ptr
            ftr['set'] = 'train'; ftr.to_parquet(f'{OUT}/train_sim{sd}_{tag}.parquet'); print(tag, 'done', sd, flush=True)
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'fleet3rt1':
        ftr, ptr = build('train', 'AS', sim_seed=3, v2='rt1'); ix, top = interactions(ptr, v); ftr = ftr.join(ix); del ptr
        ftr['set'] = 'train'; ftr.to_parquet(f'{OUT}/train_sim3_fleet3rt1.parquet'); print('fleet3rt1 done', flush=True); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'fleet3rt':
        ftr, ptr = build('train', 'AS', sim_seed=3, v2='rt'); ix, top = interactions(ptr, v); ftr = ftr.join(ix); del ptr
        ftr['set'] = 'train'; ftr.to_parquet(f'{OUT}/train_sim3_fleet3rt.parquet'); print('fleet3rt done', flush=True); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] in ('bbnorm2', 'bbnorm3'):
        v3 = sys.argv[1] == 'bbnorm3'; tag = 'bb3' if v3 else 'bb2'
        fte, pte = build('test', 'BB', bbnorm=True, v2=True, v3=v3); fun, pun = build('unlabelled', 'BB', bbnorm=True, v2=True, v3=v3)
        pbb = pd.concat([pte[['ship_id','ts','lat','lon','sog']], pun[['ship_id','ts','lat','lon','sog']]]); del pte, pun
        ix, top = interactions(pbb, v); fte = fte.join(ix); fun = fun.join(ix)
        fte['set'] = 'test'; fun['set'] = 'unl'
        fte.to_parquet(f'{OUT}/test_{tag}.parquet'); fun.to_parquet(f'{OUT}/unl_{tag}.parquet'); print(tag, 'done'); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'bbnorm':
        fte, pte = build('test', 'BB', bbnorm=True); fun, pun = build('unlabelled', 'BB', bbnorm=True)
        pbb = pd.concat([pte[['ship_id','ts','lat','lon','sog']], pun[['ship_id','ts','lat','lon','sog']]]); del pte, pun
        ix, top = interactions(pbb, v); fte = fte.join(ix); fun = fun.join(ix)
        fte['set'] = 'test'; fun['set'] = 'unl'
        fte.to_parquet(f'{OUT}/test_bbn.parquet'); fun.to_parquet(f'{OUT}/unl_bbn.parquet'); print('bbnorm done'); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'sim':
        for sd in [int(x) for x in sys.argv[2:]]:
            ftr, ptr = build('train', 'AS', sim_seed=sd)
            ix, top = interactions(ptr, v); ftr = ftr.join(ix); del ptr
            ftr['set'] = 'train'; ftr.to_parquet(f'{OUT}/train_sim{sd}.parquet'); print('sim done', sd, flush=True)
        sys.exit()
    ftr, ptr = build('train', 'AS')
    ix, top = interactions(ptr, v); ftr = ftr.join(ix); top.to_parquet(f'{OUT}/pairs_train.parquet'); del ptr
    ftr['set'] = 'train'; ftr.to_parquet(f'{OUT}/train.parquet')
    fte, pte = build('test', 'BB'); fun, pun = build('unlabelled', 'BB')
    pbb = pd.concat([pte[['ship_id','ts','lat','lon','sog','draught']], pun[['ship_id','ts','lat','lon','sog','draught']]]); del pte, pun
    ix, top = interactions(pbb, v); top.to_parquet(f'{OUT}/pairs_bb.parquet')
    fte = fte.join(ix); fun = fun.join(ix)
    fte['set'] = 'test'; fun['set'] = 'unl'
    fte.to_parquet(f'{OUT}/test.parquet'); fun.to_parquet(f'{OUT}/unl.parquet')
    print('done')
