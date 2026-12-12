import os
# Honest estimate of class-weight tuning: tune on one half of OOF, score the other half (clean-room, MIT)
import numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from evaluator import LABELS, macro_f1, shifted_macro_f1; from train import tune_weights
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); models=sys.argv[1:]
tr=pd.read_parquet(f'{R}/feats/train.parquet',columns=['n']); y=pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(tr.index).values
P=np.mean([np.load(f'{R}/oof/{m}.npy') for m in models],0); L=np.array(LABELS)
rng=np.random.default_rng(0); res={s:[] for s in [0,0.5,1.0]}; sh=[]
for rep in range(2):
    h=rng.random(len(y))<0.5
    for a,b in [(h,~h),(~h,h)]:
        w,_=tune_weights(P[a],y[a],iters=2)
        for s in res: res[s].append(macro_f1(y[b],L[np.argmax(P[b]*w**s,1)]))
        sh.append(shifted_macro_f1(y[b],P[b],lambda Q: L[np.argmax(Q*w,1)],n=10)[0])
import json; r=dict(models=models, honest={str(s):round(float(np.mean(v)),4) for s,v in res.items()}, honest_shift=round(float(np.mean(sh)),4)); print(json.dumps(r)); open(f'{R}/honest.jsonl','a').write(json.dumps(r)+'\n')
