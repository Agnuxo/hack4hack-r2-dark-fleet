# Fleet-shift tools for Dark Fleet R2: per-vessel-type quantile matching (QM) with shrinkage, feature-level ratio
# normalisation, and fleet-shift validation proxies. Clean-room code (Grok Bot for F. Angulo de Lafuente), MIT licence.
import os, sys, json, numpy as np, pandas as pd
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); F = f'{R}/feats'
FRAG = set(open(f'{R}/src/fragile.txt').read().split())
SKIP = {'set','owner_id','t_start','fw','vessel_type','flag','ix_top_type','year_built','age','has_imo','n','y'}
GEO_PRE = ('depth_m','d_com','d_fish','d_anch','d_dest','d_mpa','dist_shore_km','inland_km','current_speed','wave_height',
           'wind_speed','cur_align','lat_','gap_shore','shore_T','rssi')
BB_SOG, BB_LEN, BB_GT = 0.83, 0.80, 0.57
SOG_COLS = ['sog_mean','sog_std','sog_min','sog_max','sog_median','sog_q10','sog_q25','sog_q75','sog_q90']
MOTION = ['path_km','disp_km','rgyr','rgyr_max','step_km_mean','step_km_std','step_km_min','step_km_max','step_km_median',
          'imp_kn_mean','imp_kn_std','imp_kn_min','imp_kn_max','imp_kn_median','gap_disp_mean','gap_imp_mean']
G = np.linspace(0, 1, 201)

def is_geo(c): return c.startswith(GEO_PRE)

def num_cols(df):
    return [c for c in df.columns if c not in SKIP and c not in FRAG and pd.api.types.is_numeric_dtype(df[c])]

PHYS = ('sog_','rotv_','ix_','sb','slow_sh','mid_sh','fast_sh','h_diff_sog','night_day_sog','drift_like_sh','pc_','run')

def shifted_cols(A, B, thr=0.08, geo=False, phys=True):
    """columns whose per-type median quartile ratio B/A deviates (|log| > thr) - candidate fleet-shift families"""
    out = []
    for c in num_cols(A):
        if c not in B or (is_geo(c) and not geo): continue
        if phys and not (c.startswith(PHYS) or (geo and is_geo(c))): continue
        rs = []
        for t, ga in A.groupby('vessel_type'):
            gb = B[B.vessel_type == t]
            if len(gb) < 100 or len(ga) < 100: continue
            qa = ga[c].quantile([.25,.5,.75]).values; qb = gb[c].quantile([.25,.5,.75]).values
            m = np.abs(qa) > 1e-9
            if m.any(): rs.append(np.median(qb[m]/qa[m]))
            elif np.any(np.abs(qb) > 1e-9): rs.append(2.0)
        if rs and abs(np.log(max(np.median(rs), 1e-3))) > thr: out.append(c)
    # interaction / turn-rate / speed families are always considered
    out += [c for c in num_cols(A) if c.startswith(('ix_','rotv_','sog_')) and c not in out and c in B]
    return out

def _q(x): x = x[~np.isnan(x)]; return np.quantile(x, G) if len(x) else None

def fit_qm(src, dst, cols, k=200):
    """maps that send the distribution of src (per vessel type, shrunk to global) onto dst"""
    maps = {}
    for c in cols:
        qs_g, qd_g = _q(src[c].values.astype(float)), _q(dst[c].values.astype(float))
        if qs_g is None or qd_g is None: continue
        m = {'__all__': (qs_g, qd_g)}
        for t in src.vessel_type.dropna().unique():
            s = src.loc[src.vessel_type == t, c].values.astype(float); d = dst.loc[dst.vessel_type == t, c].values.astype(float)
            ns, nd = np.isfinite(s).sum(), np.isfinite(d).sum()
            if ns < 20 or nd < 20: continue
            m[t] = ((ns*_q(s) + k*qs_g)/(ns+k), (nd*_q(d) + k*qd_g)/(nd+k))
        maps[c] = m
    return maps

def apply_qm(df, maps, alpha=1.0):
    out = df.copy()
    for c, m in maps.items():
        x = df[c].values.astype(float); y = x.copy()
        for t in list(df.vessel_type.dropna().unique()) + [None]:
            idx = (df.vessel_type == t).values if t is not None else df.vessel_type.isna().values
            if not idx.any(): continue
            qs, qd = m.get(t, m['__all__'])
            xi = x[idx]; ok = np.isfinite(xi)
            p = (np.searchsorted(qs, xi[ok], 'left') + np.searchsorted(qs, xi[ok], 'right')) / 2 / (len(qs) - 1)
            yi = xi.copy(); yi[ok] = np.interp(np.clip(p, 0, 1), G, qd); y[idx] = yi
        out[c] = alpha*y + (1-alpha)*x
    return out

def ratio_norm(df, inverse=True):
    """feature-level version of BBNORM (inverse=True undoes the Bengal scale; False applies it)"""
    out = df.copy(); e = -1 if inverse else 1
    for c in SOG_COLS + MOTION:
        if c in out: out[c] = out[c] * BB_SOG**e
    for c in ['length_m','dim_bow_first','dim_stern_first']:
        if c in out: out[c] = out[c] * BB_LEN**e
    out['gross_tonnage'] = out.gross_tonnage * BB_GT**e
    return out

def label_shift_sample(df, seed=7, n=15000, sd=0.6):
    y = pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(df.index)
    rng = np.random.default_rng(seed); cl = sorted(y.dropna().unique())
    mult = dict(zip(cl, np.exp(rng.normal(0, sd, len(cl)))))
    w = np.array(y.map(mult).fillna(1).values, dtype=float); w = w / w.sum()
    return df.iloc[rng.choice(len(df), n, p=w)]

def ref():
    a = pd.concat([pd.read_parquet(f'{F}/train_sim1.parquet'), pd.read_parquet(f'{F}/train_sim2.parquet')])
    return a

if __name__ == '__main__':
    mode = sys.argv[1]
    A = ref()
    if mode == 'proxy':
        s3 = pd.read_parquet(f'{F}/train_sim3.parquet'); unl = pd.read_parquet(f'{F}/unl.parquet')
        a1 = pd.read_parquet(f'{F}/train_sim1.parquet')
        # V2: realistic forward fleet transform (all shifted families incl. geography), learned sim1 -> real Bengal
        cols2 = shifted_cols(a1, unl, geo=True); print('V2 forward cols', len(cols2), flush=True)
        v2 = apply_qm(s3, fit_qm(a1, unl, cols2)); v2.to_parquet(f'{F}/train_sim3_fq.parquet')
        v1 = pd.read_parquet(f'{F}/train_sim3_fleet.parquet')
        info = {'V2_cols': cols2}
        for vn, V in (('fleet', v1), ('fq', v2)):
            Vr = ratio_norm(V); Vr.to_parquet(f'{F}/train_sim3_{vn}_R.parquet')
            est = label_shift_sample(Vr)      # the correction is estimated on a label-shifted unlabelled view
            cq = shifted_cols(A, est, geo=False); cg = shifted_cols(A, est, geo=True); ca = shifted_cols(A, est, phys=False)
            mq = fit_qm(est, A, cq); mg = fit_qm(est, A, cg)
            apply_qm(Vr, fit_qm(est, A, ca)).to_parquet(f'{F}/train_sim3_{vn}_RQA.parquet')
            apply_qm(Vr, mq).to_parquet(f'{F}/train_sim3_{vn}_RQ.parquet')
            apply_qm(Vr, mq, 0.5).to_parquet(f'{F}/train_sim3_{vn}_RQ5.parquet')
            apply_qm(Vr, mg).to_parquet(f'{F}/train_sim3_{vn}_RQG.parquet')
            info[vn] = {'RQ': cq, 'RQG': cg}; print(vn, len(cq), len(cg), flush=True)
        json.dump(info, open(f'{R}/logs/proxy_cols.json', 'w'), indent=0); print('proxy done')
    if mode == 'test':   # QM on top of the ping-level BBNORM files, estimated on Bengal test+unl vs Arabian sims
        te = pd.read_parquet(f'{F}/test_bbn.parquet'); un = pd.read_parquet(f'{F}/unl_bbn.parquet')
        B = pd.concat([te, un])
        for tag, geo, alpha, ph in (('RQ', False, 1.0, True), ('RQ5', False, 0.5, True), ('RQG', True, 1.0, True), ('RQA', False, 1.0, False)):
            cols = shifted_cols(A, B, geo=geo, phys=ph); mp = fit_qm(B, A, cols)
            apply_qm(te, mp, alpha).to_parquet(f'{F}/test_bq{tag}.parquet'); apply_qm(un, mp, alpha).to_parquet(f'{F}/unl_bq{tag}.parquet')
            print(tag, len(cols), cols, flush=True)
        print('test done')
