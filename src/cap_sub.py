import os
# Damped/capped class weights: limit one class's predicted test share (safe fallback), with honest half-split + shift scores (clean-room, MIT)
# usage: cap_sub.py OUT CLASS=CAP[,CLASS=CAP...] model1 model2 ...
import numpy as np, pandas as pd, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from evaluator import LABELS, macro_f1, shifted_macro_f1, check_submission; from train import tune_weights
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); out = sys.argv[1]
if '=' not in sys.argv[2]:   # legacy positional form: OUT CLASS CAP model1 model2 ...
    caps = {sys.argv[2]: float(sys.argv[3])}; models = sys.argv[4:]
else:
    caps = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in sys.argv[2].split(',')}; models = sys.argv[3:]
tr=pd.read_parquet(f'{R}/feats/train.parquet',columns=['n']); te=pd.read_parquet(f'{R}/feats/test.parquet',columns=['n'])
y=pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(tr.index).values
P=np.mean([np.load(f'{R}/oof/{m}.npy') for m in models],0); PT=np.mean([np.load(f'{R}/oof/{m}_test.npy') for m in models],0)
L=np.array(LABELS)
def capw(w):
    w=w.copy()
    for _ in range(3):
        for cls,cap in caps.items():
            k=LABELS.index(cls)
            while (np.argmax(PT*w,1)==k).mean() > cap: w[k]*=0.93
    return w
rng=np.random.default_rng(0); hon=[]; sh=[]
for rep in range(2):
    h=rng.random(len(y))<0.5
    for a,b in [(h,~h),(~h,h)]:
        w=capw(tune_weights(P[a],y[a],iters=2)[0])
        hon.append(macro_f1(y[b],L[np.argmax(P[b]*w,1)])); sh.append(shifted_macro_f1(y[b],P[b],lambda Q: L[np.argmax(Q*w,1)],n=10)[0])
w=capw(tune_weights(P,y)[0]); pred=L[np.argmax(PT*w,1)]
sample=pd.read_csv(f'{R}/data/sample_submission.csv')
sub=pd.DataFrame({'id':te.index,'label':pred}).set_index('id').reindex(sample.id).reset_index(); path=f'{R}/submissions/{out}.csv'; sub.to_csv(path,index=False)
ok,dist=check_submission(path,sample.id)
r=dict(file=path,models=models,cap=caps,honest=round(float(np.mean(hon)),4),honest_shift=round(float(np.mean(sh)),4),format_ok=ok,share={c:round(dist.get(c,0)/len(sub),3) for c in caps},pred_dist=dist)
print(json.dumps(r)); open(f'{R}/submissions/{out}.json','w').write(json.dumps(r,indent=1)); open(f'{R}/honest.jsonl','a').write(json.dumps(r)+'\n')
