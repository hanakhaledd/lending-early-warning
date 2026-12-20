# Source: written by notebook 03 and 06 (%%writefile thesis_models_v2.py); copied here unchanged.
"""
thesis_models.py - modelling and evaluation for
"Early Warning for DeFi Exploits: Supervised Detection of Pre-Attack Account Behaviour in Lending
 Protocols Using Cross-Protocol Holdout Evaluation".

Design (Chapter 3):
  * Models: Logistic Regression (LR) and Random Forest (RF).
  * Preprocessing fitted on training data only: median imputation + missing indicators;
    LR additionally log(1+x) for heavy-tailed features (per row) and standardisation.
  * Hyperparameters, class weighting and the decision threshold are chosen by an inner grouped
    cross-validation on the TRAINING protocols only (selection by PR-AUC, threshold by max F1).
  * Leave-one-protocol-out (LOPO): each protocol is held out once; rows whose identity_group
    appears in the held-out protocol are also removed from training.
  * Pooled metrics over all held-out rows; per-protocol metrics for eligible protocols;
    95% CIs by bootstrap over held-out protocols.
"""
import warnings, time
from joblib import Parallel, delayed
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score,
                             f1_score, precision_recall_curve)
warnings.filterwarnings("ignore")

SEED = 42
NO_LOG = {"burstiness_30d", "share_gas_over_1m_30d", "fail_ratio_30d", "funded_by_mixer",
          "first_funding_is_internal", "has_created_contract"}
GROUPS = {   # feature groups (Table 3.6)
    "Account history": ["account_age_days", "n_out_total", "hours_since_first_funding_f", "first_funding_is_internal",
                        "funded_by_mixer", "hours_since_last_activity"],
    "Activity and frequency": ["n_out_30d", "n_out_7d", "n_out_24h", "n_out_1h", "n_in_30d", "n_internal_in_30d",
                               "n_distinct_to_30d"],
    "Timing and sequence": ["iat_median_min_30d", "iat_min_min_30d", "burstiness_30d"],
    "Gas usage": ["gas_used_mean_30d", "gas_used_max_30d", "share_gas_over_1m_30d"],
    "Failed transactions": ["n_failed_30d", "fail_ratio_30d"],
    "Contract deployment": ["n_contracts_created", "n_contracts_created_30d", "has_created_contract",
                            "creation_input_kb_max", "hours_since_last_creation_f", "n_calls_to_own_contracts_30d"],
    "Token and value flow": ["n_token_tx_30d", "n_distinct_tokens_30d", "n_approvals_30d", "eth_in_30d", "eth_out_30d"],
    "Protocol interaction": ["n_calls_to_victim_before"],
}

# ------------------------------------------------------------------ pipelines
def _log_cols(features):
    idx = [i for i, f in enumerate(features) if f not in NO_LOG]
    def f(X):
        X = np.array(X, dtype=float, copy=True)
        X[:, idx] = np.log1p(np.clip(X[:, idx], 0, None))
        return X
    return FunctionTransformer(f)

def make_model(name, features, **p):
    if name == "LR":
        return make_pipeline(_log_cols(features), SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=p.get("C", 1.0), class_weight=p.get("class_weight"), max_iter=5000))
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         RandomForestClassifier(n_estimators=p.get("n_estimators", 200), min_samples_leaf=p.get("min_samples_leaf", 1),
                                                max_features="sqrt", class_weight=p.get("class_weight"),
                                                random_state=SEED, n_jobs=1))

def grid(name, class_weight="tune"):
    cws = [None, "balanced"] if class_weight == "tune" else [class_weight]
    if name == "LR":
        return [dict(C=C, class_weight=cw) for C in (0.01, 0.1, 1.0, 10.0) for cw in cws]
    return [dict(min_samples_leaf=m, class_weight=(cw and "balanced_subsample")) for m in (1, 5) for cw in cws]

def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f[:-1])]) if len(t) else 0.5

# ------------------------------------------------------------------ inner model selection
def fit_select(name, X, y, inner_groups, features, class_weight="tune", n_inner=3):
    """Choose hyperparameters (incl. class weighting) by pooled out-of-fold PR-AUC of a grouped
    inner CV on the training data; choose the threshold by max F1 on those OOF scores; refit."""
    n_groups = len(np.unique(inner_groups))
    k = min(n_inner, n_groups)
    if k >= 2 and y.sum() >= 2:
        splitter = list(GroupKFold(n_splits=k).split(X, y, inner_groups))
    else:
        splitter = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED).split(X, y))
    best = (-1, None, None)
    for params in grid(name, class_weight):
        oof = np.full(len(y), np.nan)
        for tr, va in splitter:
            if len(np.unique(y[tr])) < 2: continue
            m = make_model(name, features, **params).fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        ok = ~np.isnan(oof)
        if ok.sum() == 0 or len(np.unique(y[ok])) < 2: continue
        ap = average_precision_score(y[ok], oof[ok])
        if ap > best[0]: best = (ap, params, best_threshold(y[ok], oof[ok]))
    params, thr = best[1] or grid(name, class_weight)[0], best[2] if best[2] is not None else 0.5
    model = make_model(name, features, **params).fit(X, y)
    return model, params, thr

# ------------------------------------------------------------------ outer evaluation schemes
def protocol_clusters(df):
    """Protocols linked through shared identity groups are grouped together for inner CV."""
    parent = {p: p for p in df.protocol.unique()}
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for _, g in df.groupby("identity_group"):
        ps = list(g.protocol.unique())
        for q in ps[1:]: parent[find(q)] = find(ps[0])
    return df.protocol.map(lambda p: find(p)).values

def _lopo_fold(p, df, X, y, clusters, features, name, class_weight):
    te = (df.protocol == p).values
    bad_ids = set(df.loc[te, "identity_group"])
    tr = (~te) & (~df.identity_group.isin(bad_ids)).values
    model, params, thr = fit_select(name, X[tr], y[tr], clusters[tr], features, class_weight)
    s = model.predict_proba(X[te])[:, 1]
    pred = pd.DataFrame({"row": np.where(te)[0], "protocol": p, "label": y[te], "score": s,
                         "pred": (s >= thr).astype(int), "threshold": thr, "params": str(params),
                         "n_train": int(tr.sum()), "n_excluded_identity": int(((~te) & ~tr).sum())})
    return pred, (p, model, np.where(te)[0])

def lopo(df, features, name, class_weight="tune", n_jobs=-1):
    """Leave-one-protocol-out with identity-group exclusion (folds run in parallel)."""
    df = df.reset_index(drop=True)
    X, y = df[features].astype(float).values, df.label.values
    clusters = protocol_clusters(df)
    res = Parallel(n_jobs=n_jobs)(delayed(_lopo_fold)(p, df, X, y, clusters, features, name, class_weight)
                                  for p in sorted(df.protocol.unique()))
    return pd.concat([r[0] for r in res], ignore_index=True), [r[1] for r in res]

def random_split(df, features, name, class_weight="tune", n_splits=5):
    """Comparison: stratified K-fold over rows (protocols shared between training and test)."""
    df = df.reset_index(drop=True)
    X, y = df[features].astype(float).values, df.label.values
    out, models = [], []
    for k, (tr, te) in enumerate(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X, y)):
        inner = np.random.RandomState(SEED).randint(0, 3, size=len(tr))      # random inner folds
        model, params, thr = fit_select(name, X[tr], y[tr], inner, features, class_weight)
        s = model.predict_proba(X[te])[:, 1]
        out.append(pd.DataFrame({"row": te, "protocol": df.protocol.values[te], "fold": k, "label": y[te], "score": s,
                                 "pred": (s >= thr).astype(int), "threshold": thr, "params": str(params)}))
        models.append((k, model, te))
    return pd.concat(out, ignore_index=True), models

# ------------------------------------------------------------------ metrics
def metrics(pred):
    y, s, yhat = pred.label.values, pred.score.values, pred.pred.values
    two = len(np.unique(y)) == 2
    return {"n": len(y), "attackers": int(y.sum()), "attacker_share": y.mean(),
            "PR_AUC": average_precision_score(y, s) if two else np.nan,
            "ROC_AUC": roc_auc_score(y, s) if two else np.nan,
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat, zero_division=0),
            "F1": f1_score(y, yhat, zero_division=0)}

def bootstrap_ci(pred, unit="protocol", B=1000, stat="PR_AUC"):
    rng = np.random.RandomState(SEED)
    groups = {g: d for g, d in pred.groupby(unit)}
    keys = list(groups)
    vals = []
    for _ in range(B):
        sample = pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        if sample.label.nunique() < 2: continue
        vals.append(metrics(sample)[stat])
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)

def summarise(pred, label, unit="protocol"):
    m = metrics(pred); lo, hi = bootstrap_ci(pred, unit)
    return {"setting": label, **m, "PR_AUC_CI_low": lo, "PR_AUC_CI_high": hi}

def per_protocol(pred, min_normal=5):
    rows = []
    for p, d in pred.groupby("protocol"):
        a, n = int(d.label.sum()), int((d.label == 0).sum())
        if a >= 1 and n >= min_normal:
            rank = int((d.loc[d.label == 0, "score"].values[:, None] >= d.loc[d.label == 1, "score"].values[None, :]).sum(0).min()) + 1
            rows.append({"protocol": p, "attackers": a, "normal": n, "PR_AUC": average_precision_score(d.label, d.score),
                         "ROC_AUC": roc_auc_score(d.label, d.score), "best_attacker_rank": rank,
                         "attacker_ranked_first": int(rank == 1), "recall": recall_score(d.label, d.pred, zero_division=0),
                         "false_positives": int(((d.pred == 1) & (d.label == 0)).sum())})
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ interpretation (RQ3)
def permutation_importance_pooled(df, features, models, pred, cols_sets, n_repeats=10):
    """Drop in pooled held-out PR-AUC when a feature (or a group of features) is shuffled within each
    held-out protocol. cols_sets: dict name -> list of feature names."""
    df = df.reset_index(drop=True)
    X = df[features].astype(float).values; y = df.label.values
    base_scores = np.empty(len(df)); rows_all = []
    for _, m, idx in models:
        base_scores[idx] = m.predict_proba(X[idx])[:, 1]; rows_all.append(idx)
    allidx = np.concatenate(rows_all); base = average_precision_score(y[allidx], base_scores[allidx])
    rng = np.random.RandomState(SEED); res = []
    for name, cols in cols_sets.items():
        ci = [features.index(c) for c in cols if c in features]
        if not ci: continue
        drops = []
        for _ in range(n_repeats):
            sc = np.empty(len(df))
            for _, m, idx in models:
                Xp = X[idx].copy()
                perm = rng.permutation(len(idx))
                Xp[:, ci] = Xp[perm][:, ci]
                sc[idx] = m.predict_proba(Xp)[:, 1]
            drops.append(base - average_precision_score(y[allidx], sc[allidx]))
        res.append({"feature": name, "importance_mean": np.mean(drops), "importance_sd": np.std(drops)})
    return pd.DataFrame(res).sort_values("importance_mean", ascending=False), base

def lr_coefficients(models, features):
    co = []
    for _, m, _ in models:
        co.append(m[-1].coef_[0][:len(features)])
    co = np.array(co)
    return pd.DataFrame({"feature": features, "coef_mean": co.mean(0), "coef_sd": co.std(0),
                         "same_sign_share": (np.sign(co) == np.sign(co.mean(0))).mean(0)}).sort_values("coef_mean", key=abs, ascending=False)

# ======================================================================================
#  v2 extension: XGBoost and SMOTE variants (same LOPO protocol, same selection rules)
# ======================================================================================
from xgboost import XGBClassifier
from imblearn.pipeline import make_pipeline as imb_pipeline
from imblearn.over_sampling import SMOTE

def _smote(k=5):
    # k is reduced automatically when a training split has very few attackers
    return SMOTE(k_neighbors=k, random_state=SEED)

_base_make_model = make_model
def make_model(name, features, **p):
    """LR / RF as before; XGB = gradient-boosted trees; *_SMOTE = SMOTE inside the training data only."""
    if name in ("LR", "RF"):
        return _base_make_model(name, features, **p)
    if name == "XGB":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=p.get("max_depth", 3),
                                           min_child_weight=p.get("min_child_weight", 1), subsample=0.8,
                                           colsample_bytree=0.8, scale_pos_weight=p.get("scale_pos_weight", 1.0),
                                           eval_metric="aucpr", tree_method="hist", random_state=SEED, n_jobs=1))
    k = p.get("k", 5)
    if name == "LR_SMOTE":
        return imb_pipeline(_log_cols(features), SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                            _smote(k), LogisticRegression(C=p.get("C", 1.0), max_iter=5000))
    if name == "RF_SMOTE":
        return imb_pipeline(SimpleImputer(strategy="median", add_indicator=True), _smote(k),
                            RandomForestClassifier(n_estimators=200, min_samples_leaf=p.get("min_samples_leaf", 1),
                                                   max_features="sqrt", random_state=SEED, n_jobs=1))
    if name == "XGB_SMOTE":
        return imb_pipeline(SimpleImputer(strategy="median", add_indicator=True), _smote(k),
                            XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=p.get("max_depth", 3),
                                          min_child_weight=p.get("min_child_weight", 1), subsample=0.8,
                                          colsample_bytree=0.8, eval_metric="aucpr", tree_method="hist",
                                          random_state=SEED, n_jobs=1))
    raise ValueError(name)

_base_grid = grid
def grid(name, class_weight="tune"):
    """Hyperparameter grids. For XGB, 'class weighting' = scale_pos_weight (None -> 1, 'balanced' -> normal/attacker
    ratio, filled in by fit_select). SMOTE variants use no class weighting: SMOTE replaces it."""
    if name in ("LR", "RF"):
        return _base_grid(name, class_weight)
    if name == "XGB":
        cws = [None, "balanced"] if class_weight == "tune" else [class_weight]
        return [dict(max_depth=d, min_child_weight=m, scale_pos_weight=cw) for d in (2, 3) for m in (1, 5) for cw in cws]
    if name == "LR_SMOTE":
        return [dict(C=C) for C in (0.01, 0.1, 1.0, 10.0)]
    if name == "RF_SMOTE":
        return [dict(min_samples_leaf=m) for m in (1, 5)]
    if name == "XGB_SMOTE":
        return [dict(max_depth=d, min_child_weight=m) for d in (2, 3) for m in (1, 5)]
    raise ValueError(name)

def _resolve(params, y):
    """turn symbolic settings into numbers for the given training labels"""
    p = dict(params)
    if p.get("scale_pos_weight", "x") is None: p["scale_pos_weight"] = 1.0
    if p.get("scale_pos_weight") == "balanced": p["scale_pos_weight"] = float((y == 0).sum() / max((y == 1).sum(), 1))
    return p

def _k_for(y):
    return int(max(1, min(5, (y == 1).sum() - 1)))

_base_fit_select = fit_select
def fit_select(name, X, y, inner_groups, features, class_weight="tune", n_inner=3):
    if name in ("LR", "RF"):      # unchanged code path -> identical to the main analysis
        return _base_fit_select(name, X, y, inner_groups, features, class_weight, n_inner)
    """Same rule as in the main analysis: inner GroupKFold over protocol clusters on the TRAINING data,
    configuration chosen by out-of-fold PR-AUC, threshold by max F1 on the same out-of-fold scores, then refit."""
    n_groups = len(np.unique(inner_groups))
    k = min(n_inner, n_groups)
    if k >= 2 and y.sum() >= 2:
        splitter = list(GroupKFold(n_splits=k).split(X, y, inner_groups))
    else:
        splitter = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED).split(X, y))
    best = (-1, None, None)
    for params in grid(name, class_weight):
        oof = np.full(len(y), np.nan)
        for tr, va in splitter:
            if len(np.unique(y[tr])) < 2 or y[tr].sum() < 2: continue
            p = _resolve(params, y[tr])
            if "SMOTE" in name: p["k"] = _k_for(y[tr])
            m = make_model(name, features, **p).fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        ok = ~np.isnan(oof)
        if ok.sum() == 0 or len(np.unique(y[ok])) < 2: continue
        ap = average_precision_score(y[ok], oof[ok])
        if ap > best[0]: best = (ap, params, best_threshold(y[ok], oof[ok]))
    params, thr = best[1] or grid(name, class_weight)[0], best[2] if best[2] is not None else 0.5
    p = _resolve(params, y)
    if "SMOTE" in name: p["k"] = _k_for(y)
    model = make_model(name, features, **p).fit(X, y)
    return model, params, thr
