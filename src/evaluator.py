# Local evaluator for Dark Fleet R2 (clean-room, MIT). Official metric = macro-F1 over 18 classes.
import numpy as np
from sklearn.metrics import f1_score
LABELS = ['cargo_transit','tanker_transit','sanctions_tanker','at_anchor','rendezvous_wait','drifting_breakdown','trawling',
          'longlining','purse_seining','research_survey','mpa_fishing','unlicensed_fishing','fuel_transfer','catch_transshipment',
          'rescue_assist','gps_spoofing','identity_swap','going_dark']

def macro_f1(y_true, y_pred):
    # all 18 classes count equally (absent predicted classes score 0)
    return f1_score(y_true, y_pred, labels=LABELS, average='macro', zero_division=0)

def per_class(y_true, y_pred):
    return dict(zip(LABELS, f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)))

def shifted_macro_f1(y_true, proba, decide, n=20, alpha=1.0, seed=0):
    """Prior-shift stress test: resample validation rows to Dirichlet class priors, score decide(proba_subset)."""
    rng = np.random.default_rng(seed); y_true = np.asarray(y_true); out = []
    idx_by = {c: np.where(y_true == c)[0] for c in LABELS}
    for _ in range(n):
        pri = rng.dirichlet(np.full(len(LABELS), alpha)) * 0.7 + 0.3/len(LABELS)
        cnt = rng.multinomial(len(y_true), pri)
        idx = np.concatenate([rng.choice(idx_by[c], k, replace=True) for c, k in zip(LABELS, cnt) if k and len(idx_by[c])])
        out.append(macro_f1(y_true[idx], decide(proba[idx])))
    return float(np.mean(out)), float(np.std(out))

def check_submission(path, test_ids):
    import pandas as pd
    s = pd.read_csv(path)
    ok = list(s.columns) == ['id','label'] and len(s) == len(test_ids) and s.id.is_unique \
         and set(s.id) == set(test_ids) and s.label.isin(LABELS).all() and s.notna().all().all()
    return bool(ok), s.label.value_counts().to_dict()
