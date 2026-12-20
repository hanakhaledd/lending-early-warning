"""
scanner.py - live scanner of the Lending Early Warning dashboard.

For any wallet, on any of the six blockchains of the thesis, at any moment (now or in the past), it downloads the
wallet's public history from the free explorer API and builds the 45 features of the thesis: 32 behavioural features
(history.py) and 13 contract-code features (contract_code.py). It then scores the wallet with Logistic Regression,
Random Forest and XGBoost and explains each score with SHAP.

The three models were trained once on all 370 accounts of the thesis at horizon 0, with the thesis procedure
(tuning, class weighting and threshold chosen by grouped inner cross-validation), and are loaded from
models/frozen_models.pkl. They are not an evaluation: the thesis results come from leave-one-protocol-out evaluation.

The moment of the scan plays the role of the cutoff at horizon 0: only events at or before it are used.
The score is a ranking signal for review, not proof of an attack.
"""
import json, re, time
import numpy as np
import pandas as pd

import history as P
import contract_code as CT
import code_recovery as R

MODELS = {"RF": "Random Forest", "LR": "Logistic Regression", "XGB": "XGBoost"}
CHAINS = {"mainnet": "Ethereum", "arbitrum": "Arbitrum", "polygon": "Polygon",
          "avalanche": "Avalanche", "mantle": "Mantle", "hyperevm": "HyperEVM"}
CODE = list(CT.CODE_FEATURES)
ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")


class Rejected(Exception):
    """The wallet cannot be scored under the thesis rules; the message says why."""


# ---------------------------------------------------------------- frozen models
def load_frozen(path):
    """Load the three trained models, the 45 feature names and the class medians used for comparison."""
    import pickle
    import model_parts  # noqa: F401  (the saved Logistic Regression model uses its log(1 + x) step)
    with open(path, "rb") as fh:
        d = pickle.load(fh)
    assert len(d["features"]) == 45
    return d["models"], d["features"], d["ref"]


def contributions(name, pipe, X, n_features):
    """SHAP contribution of each feature (same rule as the v3 dashboard).
    RF: TreeSHAP (probability units). XGB: built-in TreeSHAP (log-odds). LR: coefficient x standardised value
    (exact for a linear model, log-odds). Missing-value indicator columns are folded back into their feature."""
    import shap, xgboost
    steps = pipe.steps
    Z = X
    for _, step in steps[:-1]:
        Z = step.transform(Z)
    est = steps[-1][1]
    if name == "LR":
        C = est.coef_[0] * Z
    elif name == "RF":
        sv = shap.TreeExplainer(est).shap_values(Z, check_additivity=False)
        C = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
    else:
        C = est.get_booster().predict(xgboost.DMatrix(Z), pred_contribs=True)[:, :-1]
    C = np.asarray(C, dtype=float)
    out = C[:, :n_features].copy()
    imp = [s for _, s in steps if hasattr(s, "indicator_")][0]
    if imp.indicator_ is not None:
        for j, fi in enumerate(imp.indicator_.features_):
            out[:, fi] += C[:, n_features + j]
    return out


# ---------------------------------------------------------------- live features
def wallet_features(ex, chain, address, as_of_ts, recover_lost_code=True, say=lambda s: None):
    """Download the wallet's history up to `as_of_ts` and build the 45 features. Raises Rejected."""
    a = address.strip().lower()
    if not ADDR_RE.match(a):
        raise Rejected("This is not a valid address (0x followed by 40 hexadecimal characters).")
    if chain not in CHAINS:
        raise Rejected(f"Unknown chain: {chain}")
    cid = P.CHAIN_IDS[chain]
    say("Finding the block at the chosen time")
    end = P.block_by_ts(ex, chain, as_of_ts)
    if end is None:
        raise Rejected("The explorer did not return a block for this time. Try again, or choose another time.")
    say("Checking that the address is a wallet")
    if not P.is_eoa(ex, chain, a, end):
        raise Rejected("This address has not sent any transaction before this time. The thesis scores wallets "
                       "(externally owned accounts) that send transactions; contracts and unused addresses are not scored.")
    say("Downloading the public history (transactions, internal transfers, token transfers)")
    txs, tr1, e1 = P.account_list(ex, chain, "txlist", a, 0, end)
    itxs, tr2, e2 = P.account_list(ex, chain, "txlistinternal", a, 0, end)
    ttxs, tr3, e3 = P.account_list(ex, chain, "tokentx", a, 0, end)
    if e1 or e2 or e3:
        raise Rejected("The explorer returned an error while downloading the history. Please try again.")
    first_ts = P.first_tx_ts(ex, chain, a, end)
    cutoff = int(as_of_ts)
    keep = lambda L: [x for x in L if int(x["timeStamp"]) <= cutoff and int(x["blockNumber"]) <= end]
    Tx, I, K = keep(txs), keep(itxs), keep(ttxs)
    if not (Tx or I or K):
        raise Rejected("No activity before this time.")
    say("Building the 32 behavioural features")
    f, audit = P.build_features(a, cutoff, Tx, I, K, first_ts if first_ts and first_ts <= cutoff else None, set(), cid)
    row = P.prepare_features(pd.DataFrame([f])).iloc[0].to_dict()

    say("Finding the contracts the wallet deployed and reading their code")
    cs, info = CT.deployed_contracts(ex, chain, a, end + 1, "")
    lost = []
    for c in cs:
        code = ""
        if c["ok"]:
            code = c["init_code"] if c["via"] == "direct" else CT.runtime_code(ex, chain, c["contract"])
        c["code_source"] = "read" if len(code) > 2 else ("failed deployment" if not c["ok"] else "unreadable")
        if len(code) <= 2 and c["ok"] and c["via"] == "factory":
            lost.append(c)
        c["_code"] = code
    if lost and recover_lost_code:
        say(f"Recovering the code of {len(lost)} self-destructed contract(s) from their creation record")
        got = R.recover(ex, chain, [{"contract": c["contract"], "tx_hash": c["tx_hash"], "created_block": c["created_block"]}
                                    for c in lost])
        for c in lost:
            code, src = got.get(c["contract"], ("", "not found"))
            if len(code) > 2:
                c["_code"], c["code_source"] = code, "recovered (" + src + ")"
    for c in cs:
        code = c.pop("_code")
        c.pop("init_code", None)
        c["code_readable"] = int(len(code) > 2)
        c["signals"] = CT.contract_signals(code) if c["code_readable"] else None
    code_f = CT.account_code_features(cs, cutoff)
    row.update(code_f)
    meta = {"address": a, "chain": chain, "as_of_ts": cutoff, "block": end, "n_tx": len(Tx), "n_internal": len(I),
            "n_token": len(K), "truncated": bool(tr1 or tr2 or tr3), "first_ts": first_ts,
            "factory_tx_checked": info.get("factory_tx_checked", 0), "source": ex.source.get(chain, "etherscan"),
            "lost_code": len(lost), "recovered_code": sum(c["code_source"].startswith("recovered") for c in cs)}
    return row, cs, meta


def score(models, F, row):
    """Scores, thresholds and SHAP contributions of the three models for one feature row."""
    X = np.array([[row.get(f, np.nan) for f in F]], dtype=float)
    out = {}
    for name, m in models.items():
        s = float(m["pipe"].predict_proba(X)[0, 1])
        out[name] = {"score": s, "threshold": m["threshold"], "alert": s >= m["threshold"],
                     "contrib": contributions(name, m["pipe"], X, len(F))[0]}
    return out


def scan(ex, models, F, chain, address, as_of_ts=None, recover_lost_code=True, say=lambda s: None):
    """Full live pipeline for one wallet."""
    as_of_ts = int(as_of_ts or time.time())
    t0, c0 = time.time(), ex.ncalls
    row, contracts, meta = wallet_features(ex, chain, address, as_of_ts, recover_lost_code, say)
    say("Scoring with the three models")
    res = score(models, F, row)
    meta.update(api_calls=ex.ncalls - c0, seconds=round(time.time() - t0, 1))
    return {"row": row, "contracts": contracts, "meta": meta, "scores": res}
