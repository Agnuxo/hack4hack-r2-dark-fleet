import os
# Stage-2 "partner" features: predicted class probabilities of each ship's closest co-located ship (clean-room, MIT).
import numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from evaluator import LABELS
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); m = sys.argv[1]
tr = pd.read_parquet(f'{R}/feats/train.parquet', columns=['n']); te = pd.read_parquet(f'{R}/feats/test.parquet', columns=['n']); un = pd.read_parquet(f'{R}/feats/unl.parquet', columns=['n'])
P_tr = pd.DataFrame(np.load(f'{R}/oof/{m}.npy'), index=tr.index, columns=LABELS)
P_bb = pd.concat([pd.DataFrame(np.load(f'{R}/oof/{m}_test.npy'), index=te.index, columns=LABELS),
                  pd.DataFrame(np.load(f'{R}/oof/{m}_unl.npy'), index=un.index, columns=LABELS)])
keep = ['fuel_transfer','catch_transshipment','rescue_assist','drifting_breakdown','identity_swap','rendezvous_wait','at_anchor','trawling','longlining','purse_seining','cargo_transit','tanker_transit']
for nm, idx, pairs, P in (('train', tr.index, 'pairs_train', P_tr), ('test', te.index, 'pairs_bb', P_bb), ('unl', un.index, 'pairs_bb', P_bb)):
    pr = pd.read_parquet(f'{R}/feats/{pairs}.parquet'); pr = pr[pr.n2 >= 2]
    x = P.reindex(pr.ship_id_o.values)[keep]; x.index = pr.index
    x = x.add_prefix('p2_').reindex(idx)
    x.to_parquet(f'{R}/feats/p2_{nm}.parquet'); print(nm, x.notna().mean().iloc[0])
