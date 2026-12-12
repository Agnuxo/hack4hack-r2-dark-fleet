import os
# Dark Fleet R2 trainer / CV (clean-room, MIT).
import numpy as np, pandas as pd, lightgbm as lgb, json, sys, time, argparse
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import LABELS, macro_f1, per_class, shifted_macro_f1
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2')
PSEUDO_IDX = set()
DROP = ['set','owner_id','t_start','fw','lat_mean','lat_std','lat_min','lat_max','lat_median','y']
CAT = ['vessel_type','flag','ix_top_type']

def load(extra=None):
    tr = pd.read_parquet(f'{R}/feats/train.parquet'); te = pd.read_parquet(f'{R}/feats/test.parquet'); un = pd.read_parquet(f'{R}/feats/unl.parquet')
    if extra:
        for e in extra:
            for df, nm in ((tr,'train'),(te,'test'),(un,'unl')):
                x = pd.read_parquet(f'{R}/feats/{e}_{nm}.parquet'); df[x.columns] = x.reindex(df.index)
    y = pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(tr.index)
    return tr, te, un, y

def prep(dfs, drop_extra=()):
    allx = pd.concat(dfs, keys=range(len(dfs)))
    cols = [c for c in allx.columns if c not in DROP and c not in drop_extra]
    X = allx[cols].copy()
    for c in CAT:
        if c in X: X[c] = X[c].astype('category')
    return [X.xs(i) for i in range(len(dfs))]

def params(a):
    return dict(objective='multiclass', num_class=18, learning_rate=a.lr, num_leaves=a.leaves, min_child_samples=a.mcs,
                feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=a.threads, seed=a.seed)

def class_w(y, power):
    cnt = y.value_counts(); w = (cnt.max()/cnt)**power
    return y.map(w).values

def fit_predict(Xa, ya, Xb_list, a, wa=None):
    yi = ya.map({l:i for i,l in enumerate(LABELS)}).values
    if getattr(a, 'pseudo', None):
        wa = np.where(ya.index.isin(PSEUDO_IDX), a.pseudo_w, 1.0)
    w = class_w(ya, a.cw) if wa is None else wa * class_w(ya, a.cw)
    d = lgb.Dataset(Xa, yi, weight=w, categorical_feature=[c for c in CAT if c in Xa], free_raw_data=False)
    m = lgb.train(params(a), d, num_boost_round=a.rounds)
    return m, [m.predict(Xb) for Xb in Xb_list]

def tune_weights(P, y, iters=3):
    """coordinate ascent of per-class multiplicative weights on probabilities to maximise macro-F1"""
    w = np.ones(P.shape[1]); grid = np.exp(np.linspace(-2, 2, 21))
    yv = np.asarray(y); best = macro_f1(yv, np.array(LABELS)[np.argmax(P*w, 1)])
    for _ in range(iters):
        for k in range(P.shape[1]):
            bk = w[k]
            for g in grid:
                w[k] = g; s = macro_f1(yv, np.array(LABELS)[np.argmax(P*w, 1)])
                if s > best + 1e-6: best, bk = s, g
            w[k] = bk
    return w, best

def em_prior(P, train_prior, iters=50):
    """Saerens EM: estimate test priors and adjust posteriors"""
    q = train_prior.copy()
    for _ in range(iters):
        A = P * (q/train_prior); A /= A.sum(1, keepdims=True)
        q = A.mean(0)
    return q, A

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='base'); ap.add_argument('--lr', type=float, default=0.05); ap.add_argument('--leaves', type=int, default=31)
    ap.add_argument('--mcs', type=int, default=20); ap.add_argument('--rounds', type=int, default=400); ap.add_argument('--cw', type=float, default=0.5)
    ap.add_argument('--threads', type=int, default=6); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--extra', nargs='*', default=[]); ap.add_argument('--drop', nargs='*', default=[])
    ap.add_argument('--clean', type=float, default=0.0, help='drop train rows whose OOF prob of given label < thr, then refit')
    ap.add_argument('--full', action='store_true', help='also fit full train and predict test')
    ap.add_argument('--pseudo', nargs='*', default=[], help='models whose Bengal-unlabelled probs give pseudo-labels')
    ap.add_argument('--pseudo_thr', type=float, default=0.7); ap.add_argument('--pseudo_w', type=float, default=0.5)
    ap.add_argument('--bb', default='', help="suffix for Bengal feature files, e.g. '_bbn' (fleet-normalised)")
    ap.add_argument('--clean_oof', nargs='*', default=[], help='use averaged saved OOF of these models as cleaning signal (iterative cleaning round)')
    ap.add_argument('--train_sets', nargs='*', default=['train'], help='feature files used for fitting (train, train_thin1, ...)')
    ap.add_argument('--val_extra', nargs='*', default=[], help='extra validation feature files (fleet-shift proxies), scored with the same fold models')
    ap.add_argument('--train_tf', default='', help="feature-level transform of the train sets: 'fleet' = Arabian rescaled to Bengal fleet scale")
    ap.add_argument('--fit_only', action='store_true', help='skip CV: refit on full train (cleaning mask from --clean_oof) and predict test/unl only')
    ap.add_argument('--val_set', default='train', help='feature file used for validation (train_thin2 mimics Bengal reporting)')
    a = ap.parse_args(); t0 = time.time()
    tr, te, un, y = load(a.extra)
    if a.bb:
        te0, un0 = te, un
        te = pd.read_parquet(f'{R}/feats/test{a.bb}.parquet').reindex(te0.index); un = pd.read_parquet(f'{R}/feats/unl{a.bb}.parquet').reindex(un0.index)
        for c in te0.columns:
            if c not in te: te[c] = te0[c]; un[c] = un0[c]
    sets = {s_: pd.read_parquet(f'{R}/feats/{s_}.parquet').reindex(tr.index) for s_ in set(a.train_sets + [a.val_set] + a.val_extra) if s_ != 'train'}
    if a.train_tf == 'fleet':
        from fleetqm import ratio_norm
        for s_ in a.train_sets: sets[s_] = ratio_norm(sets[s_], inverse=False)
    for s_ in sets:
        for e in a.extra:
            fn = f'{R}/feats/{e}_{s_}.parquet'
            x = pd.read_parquet(fn if os.path.exists(fn) else f'{R}/feats/{e}_train.parquet'); sets[s_][x.columns] = x.reindex(sets[s_].index)
    sets['train'] = tr
    names = sorted(sets); Xs = prep([sets[n_] for n_ in names] + [te, un], a.drop)
    XS = dict(zip(names, Xs[:len(names)])); Xte, Xun = Xs[len(names):]
    Xtr = XS['train']; Xval = XS[a.val_set]
    PS = None
    if a.pseudo:
        pu = np.mean([np.load(f'{R}/oof/{m}_unl.npy') for m in a.pseudo], 0)
        sel = pu.max(1) >= a.pseudo_thr
        PS = (Xun[sel], pd.Series(np.array(LABELS)[pu[sel].argmax(1)], index=Xun.index[sel]))
        PSEUDO_IDX.update(PS[1].index)
        print('pseudo rows', sel.sum(), PS[1].value_counts().to_dict(), flush=True)
    def stack(idx):
        Xa = pd.concat([XS[n_].iloc[idx] for n_ in a.train_sets]); ya = pd.concat([y.iloc[idx]]*len(a.train_sets))
        if PS is not None:
            Xa = pd.concat([Xa, PS[0]]); ya = pd.concat([ya, PS[1]])
        return Xa, ya
    EXO = {}
    oof = np.zeros((len(Xtr), 18)); skf = StratifiedKFold(a.folds, shuffle=True, random_state=0)
    if a.fit_only:
        keep = np.ones(len(y), bool)
        if a.clean > 0:
            oo = np.mean([np.load(f'{R}/oof/{m}.npy') for m in a.clean_oof], 0); yi = y.map({l:i for i,l in enumerate(LABELS)}).values
            keep = oo[np.arange(len(yi)), yi] >= a.clean
        Xfit, ytr = stack(np.where(keep)[0]); m, (pt, pu) = fit_predict(Xfit, ytr, [Xte, Xun], a)
        np.save(f'{R}/oof/{a.name}_test.npy', pt); np.save(f'{R}/oof/{a.name}_unl.npy', pu); m.save_model(f'{R}/oof/{a.name}.lgb')
        print('fit_only', a.name, 'keep', keep.mean(), 'test pred dist', pd.Series(np.array(LABELS)[pt.argmax(1)]).value_counts().to_dict(), round(time.time()-t0)); sys.exit()
    if a.clean_oof:
        oof = np.mean([np.load(f'{R}/oof/{m}.npy') for m in a.clean_oof], 0)
    else:
      for k, (ia, ib) in enumerate(skf.split(Xtr, y)):
        Xa, ya = stack(ia)
        _, pbs = fit_predict(Xa, ya, [Xval.iloc[ib]] + ([XS[e].iloc[ib] for e in a.val_extra] if a.clean <= 0 else []), a); oof[ib] = pbs[0]
        for e, pe in zip(a.val_extra if a.clean <= 0 else [], pbs[1:]): EXO.setdefault(e, np.zeros((len(Xtr), 18)))[ib] = pe
    if a.clean > 0:
        yi = y.map({l:i for i,l in enumerate(LABELS)}).values
        keep = oof[np.arange(len(yi)), yi] >= a.clean
        print('clean keeps', keep.mean()); oof = np.zeros_like(oof)
        for k, (ia, ib) in enumerate(skf.split(Xtr, y)):
            Xa, ya = stack(ia[keep[ia]])
            _, pbs = fit_predict(Xa, ya, [Xval.iloc[ib]] + [XS[e].iloc[ib] for e in a.val_extra], a); oof[ib] = pbs[0]
            for e, pe in zip(a.val_extra, pbs[1:]): EXO.setdefault(e, np.zeros((len(Xtr), 18)))[ib] = pe
    pred = np.array(LABELS)[oof.argmax(1)]
    f1 = macro_f1(y, pred)
    w, f1w = tune_weights(oof, y)
    sh = shifted_macro_f1(y.values, oof, lambda P: np.array(LABELS)[np.argmax(P*w, 1)])
    res = dict(name=a.name, cv_f1=round(f1, 4), cv_f1_tuned=round(f1w, 4), shift_f1=round(sh[0], 4), args=vars(a), secs=round(time.time()-t0))
    for e, pe in EXO.items():
        np.save(f'{R}/oof/{a.name}__{e}.npy', pe)
        res['px_'+e] = [round(macro_f1(y, np.array(LABELS)[pe.argmax(1)]), 4), round(macro_f1(y, np.array(LABELS)[np.argmax(pe*w, 1)]), 4)]
    print(json.dumps(res)); print({k: round(v, 3) for k, v in per_class(y, pred).items()})
    np.save(f'{R}/oof/{a.name}.npy', oof); np.save(f'{R}/oof/{a.name}_w.npy', w)
    with open(f'{R}/results.jsonl', 'a') as fh: fh.write(json.dumps(res)+'\n')
    if a.full:
        Xfit, ytr = stack(np.where(keep)[0] if a.clean > 0 else np.arange(len(y)))
        m, (pt, pu) = fit_predict(Xfit, ytr, [Xte, Xun], a)
        np.save(f'{R}/oof/{a.name}_test.npy', pt); np.save(f'{R}/oof/{a.name}_unl.npy', pu)
        imp = pd.Series(m.feature_importance('gain'), index=Xfit.columns).sort_values(ascending=False)
        imp.to_csv(f'{R}/oof/{a.name}_imp.csv')
        print('test pred dist', pd.Series(np.array(LABELS)[pt.argmax(1)]).value_counts().to_dict())
