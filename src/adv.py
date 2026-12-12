import os
# adversarial validation: which features separate a train-feature set from Bengal test (clean-room, MIT)
import pandas as pd, numpy as np, lightgbm as lgb, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train as T
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2')
name = sys.argv[1]; drop = sys.argv[2:]
a = pd.read_parquet(f'{R}/feats/{name}.parquet'); te = pd.read_parquet(f'{R}/feats/' + os.environ.get('ADV_TARGET', 'test') + '.parquet')
Xa, Xte = T.prep([a, te], drop)
X = pd.concat([Xa, Xte]); t = np.r_[np.zeros(len(Xa)), np.ones(len(Xte))]
m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=4, colsample_bytree=0.5)
p = cross_val_predict(m, X, t, cv=3, method='predict_proba')[:, 1]; print(name, 'adv AUC', round(roc_auc_score(t, p), 4))
m.fit(X, t); print(pd.Series(m.booster_.feature_importance('gain'), index=X.columns).sort_values(ascending=False).head(20).round(0).to_dict())
