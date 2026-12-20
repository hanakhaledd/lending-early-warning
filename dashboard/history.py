"""
history.py - live scanner of the Lending Early Warning dashboard.
Download a wallet's public history from free block explorers and build the 32 behavioural features.
"""
import json, os, time, hashlib, random
from urllib.parse import urlparse
import requests
import numpy as np
import pandas as pd


CHAIN_IDS = {"mainnet": 1, "bsc": 56, "base": 8453, "arbitrum": 42161, "polygon": 137,
             "avalanche": 43114, "optimism": 10, "fantom": 250, "linea": 59144,
             "gnosis": 100, "blast": 81457, "zksync": 324, "mantle": 5000,
             "hyperevm": 999, "citrea": 4114}


FALLBACKS = {
    "optimism": [("blockscout", "https://optimism.blockscout.com/api")],
    "gnosis":   [("blockscout", "https://gnosis.blockscout.com/api")],
    "base":     [("blockscout", "https://base.blockscout.com/api")],
    "avalanche": [("routescan", "https://api.routescan.io/v2/network/mainnet/evm/43114/etherscan/api")],
    "mainnet":  [("blockscout", "https://eth.blockscout.com/api")],
    "arbitrum": [("blockscout", "https://arbitrum.blockscout.com/api")],
    "polygon":  [("blockscout", "https://polygon.blockscout.com/api")],
}


HOST_RATE = {"api.etherscan.io": 4.5}     # calls per second per host


DEFAULT_FALLBACK_RATE = 1.5               # slower for free fallbacks (avoids "too many requests")


TORNADO = {
    1: {"0x12d66f87a04a9e220743712ce6d9bb1b5616b8fc",   # 0.1 ETH
        "0x47ce0c6ed5b0ce3d3a51fdb1c52dc66a7c3c2936",   # 1 ETH
        "0x910cbd523d972eb0a6f4cae4618ad62622b39dbf",   # 10 ETH
        "0xa160cdab225685da1d56aa342ad8841c3b53f291",   # 100 ETH
        "0xd90e2f925da726b50c4ed8d0fb90ad053324f31b"},  # router
    56: {"0x84443cfd09a48af6ef360c6976c5392ac5023a1f", "0xd47438c816c9e7f2e2888e060936a499af9582b3",
         "0x330bdfade01ee9bf63c209ee33102dd334618e0a", "0x1e34a77868e19a6647b1f2f47b51ed72dede95dd"},
}


SEL_APPROVE = "0x095ea7b3"


class ChainUnavailable(Exception):
    pass


class Explorer:
    def __init__(self, api_key, cache_dir, blockscout_key=None, use_fallbacks=True):
        self.key, self.cache_dir, self.bs_key = api_key, cache_dir, blockscout_key
        self.use_fallbacks = use_fallbacks
        self.last = {}                 # host -> time of last call
        self.blocked = set()           # chains Etherscan's free tier refuses
        self.dead = {}                 # chain -> reason (no working free source)
        self.source = {}               # chain -> source actually used
        self.ncalls, self.nerrors = 0, 0
        self.session = requests.Session()
        os.makedirs(cache_dir, exist_ok=True)

    def _cache_path(self, chain, params):
        h = hashlib.sha1(json.dumps([chain, sorted(params.items())]).encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{chain}_{h}.json")

    def _get(self, url, params, tries=8):
        host = urlparse(url).netloc
        gap = 1.0 / HOST_RATE.get(host, DEFAULT_FALLBACK_RATE)
        last_reply = ""
        for attempt in range(tries):
            wait = gap - (time.time() - self.last.get(host, 0))
            if wait > 0: time.sleep(wait)
            self.last[host] = time.time(); self.ncalls += 1
            try:
                r = self.session.get(url, params=params, timeout=45)
                last_reply = f"HTTP {r.status_code}: {r.text[:160]!r}"
                if r.status_code == 429:
                    time.sleep(min(2 * (attempt + 1), 20)); continue
                j = r.json()
            except Exception as e:
                last_reply = last_reply or repr(e)[:160]
                time.sleep(min(2 ** attempt, 20)); continue
            msg = json.dumps(j)[:300].lower()
            if "rate limit" in msg or "too many" in msg:
                time.sleep(min(2 * (attempt + 1), 20)); continue
            return j
        raise RuntimeError(f"API failed after retries: {url} | last reply: {last_reply}")

    def call(self, chain, **params):
        """JSON 'result' (list/dict/str), [] for 'no records', None for an error. Cached on disk."""
        p = self._cache_path(chain, params)
        if os.path.exists(p):
            return json.load(open(p))["result"]
        if chain in self.dead:
            raise ChainUnavailable(chain)
        res, src = None, None
        if chain not in self.blocked:
            q = dict(params, chainid=CHAIN_IDS[chain], apikey=self.key)
            j = self._get("https://api.etherscan.io/v2/api", q)
            m = (str(j.get("result", "")) + str(j.get("message", ""))).lower()
            if "invalid api key" in m:
                raise RuntimeError("Etherscan rejected the API key - check ETHERSCAN_KEY")
            if "not supported for this chain" in m or "upgrade your api plan" in m \
                    or "unsupported chainid" in m:
                self.blocked.add(chain)
            else:
                res, src = self._result(j), "etherscan"
        if src is None and self.use_fallbacks:
            for name, url in FALLBACKS.get(chain, []):
                q = self._to_fallback(name, params)
                if q is None: continue
                if name == "blockscout" and self.bs_key: q["apikey"] = self.bs_key
                try:
                    j = self._get(url, q)
                except RuntimeError as e:
                    self.dead[chain] = f"Etherscan free tier refuses it; {name} failed: {e}"
                    print(f"[{chain}] skipped -> {self.dead[chain][:200]}")
                    raise ChainUnavailable(chain)
                res, src = self._result(j), name
                break
        if src is None:
            self.dead.setdefault(chain, "Etherscan free tier refuses it; no working free fallback")
            raise ChainUnavailable(chain)
        self.source[chain] = src
        if res is None:
            self.nerrors += 1
        else:                        # errors are never cached, so a re-run retries them
            json.dump({"result": res, "src": src}, open(p, "w"))
        return res

    @staticmethod
    def _result(j):
        if "jsonrpc" in j:
            return j.get("result")
        if str(j.get("status")) == "1":
            return j.get("result")
        r = j.get("result")
        msg = str(j.get("message", "")).lower()
        if isinstance(r, list): return r
        if "no transactions" in msg or "no records" in msg or "no token transfers" in msg \
                or "no internal transactions" in msg:
            return []
        return None

    @staticmethod
    def _to_fallback(name, params):
        if params.get("module") == "proxy" and name == "blockscout":
            if params.get("action") in ("eth_getTransactionByHash", "eth_getTransactionReceipt"):
                return {"module": "transaction", "action": "gettxinfo", "txhash": params["txhash"]}
            return None
        return dict(params)


def block_by_ts(ex, chain, ts):
    r = ex.call(chain, module="block", action="getblocknobytime", timestamp=str(int(ts)), closest="before")
    if isinstance(r, dict): r = r.get("blockNumber")          # Blockscout answers {"blockNumber": ...}
    try: return int(r)
    except Exception: return None


def account_list(ex, chain, action, address, start, end, max_rows=10000):
    """txlist / txlistinternal / tokentx for an address in [start, end], newest first.
    Returns (rows, truncated, error)."""
    rows, endb, error = [], end, False
    while True:
        r = ex.call(chain, module="account", action=action, address=address,
                    startblock=str(start), endblock=str(endb), page="1",
                    offset=str(min(10000, max_rows)), sort="desc")
        if r is None:
            error = True; break
        rows += r
        if len(r) < min(10000, max_rows) or len(rows) >= max_rows: break
        endb = int(r[-1]["blockNumber"])
        if endb <= start: break
    seen, out = set(), []
    for x in rows:
        k = (x.get("hash"), x.get("traceId", x.get("logIndex", "")), x.get("from"), x.get("to"),
             x.get("value"), x.get("contractAddress", ""))
        if k in seen: continue
        seen.add(k); out.append(x)
    return out[:max_rows], len(out) >= max_rows, error


def first_tx_ts(ex, chain, address, end):
    """Exact time of the account's first activity (oldest normal/internal/token tx)."""
    ts = []
    for action in ("txlist", "txlistinternal", "tokentx"):
        r = ex.call(chain, module="account", action=action, address=address, startblock="0",
                    endblock=str(end), page="1", offset="1", sort="asc") or []
        ts += [int(x["timeStamp"]) for x in r if x.get("timeStamp")]
    return min(ts) if ts else None


def is_eoa(ex, chain, address, end):
    """An address that SENT a normal transaction is an EOA (contracts cannot)."""
    r = ex.call(chain, module="account", action="txlist", address=address, startblock="0",
                endblock=str(end), page="1", offset="50", sort="asc") or []
    return any(x["from"].lower() == address for x in r)


def build_features(acct, cutoff_ts, txs, itxs, ttxs, first_ts, victims, chain_id):
    """txs/itxs/ttxs already restricted to events at or before cutoff_ts."""
    a = acct.lower(); W30, W7, W24, W1 = 30 * 86400, 7 * 86400, 86400, 3600
    out_ = [x for x in txs if x["from"].lower() == a]
    in_ = [x for x in txs if (x.get("to") or "").lower() == a]
    def within(rows, w): return [x for x in rows if cutoff_ts - int(x["timeStamp"]) < w]
    out30 = within(out_, W30)
    ts_out = sorted(int(x["timeStamp"]) for x in out30)
    iat = np.diff(ts_out) / 60.0 if len(ts_out) > 1 else np.array([])
    gas = np.array([int(x.get("gasUsed") or 0) for x in out30], dtype=float)
    gp = np.array([int(x.get("gasPrice") or 0) for x in out30], dtype=float) / 1e9
    created = [x for x in out_ if not x.get("to") and x.get("contractAddress")]
    own = {x["contractAddress"].lower() for x in created}
    in_int = [x for x in itxs if (x.get("to") or "").lower() == a]
    tornado = TORNADO.get(chain_id, set())
    fund_events = sorted([(int(x["timeStamp"]), x["from"].lower(), "normal") for x in in_ if int(x["value"]) > 0] +
                         [(int(x["timeStamp"]), x["from"].lower(), "internal") for x in in_int if int(x["value"]) > 0])
    all_ts = [int(x["timeStamp"]) for x in txs + itxs + ttxs]
    last_create = max([int(x["timeStamp"]) for x in created], default=None)
    nonces = [int(x["nonce"]) for x in out_ if x.get("nonce") not in (None, "")]
    f = {
        "account_age_days": (cutoff_ts - first_ts) / 86400 if first_ts else np.nan,
        "n_out_total": (max(nonces) + 1) if nonces else len(out_),
        "n_out_30d": len(out30), "n_out_7d": len(within(out_, W7)),
        "n_out_24h": len(within(out_, W24)), "n_out_1h": len(within(out_, W1)),
        "n_in_30d": len(within(in_, W30)), "n_internal_in_30d": len(within(in_int, W30)),
        "n_token_tx_30d": len(within(ttxs, W30)),
        "n_distinct_tokens_30d": len({x["contractAddress"].lower() for x in within(ttxs, W30)}),
        "n_distinct_to_30d": len({x["to"].lower() for x in out30 if x.get("to")}),
        "iat_median_min_30d": float(np.median(iat)) if iat.size else np.nan,
        "iat_min_min_30d": float(iat.min()) if iat.size else np.nan,
        "burstiness_30d": float((iat.std() - iat.mean()) / (iat.std() + iat.mean()))
                          if iat.size > 1 and (iat.std() + iat.mean()) > 0 else np.nan,
        "gas_used_mean_30d": float(gas.mean()) if gas.size else 0.0,
        "gas_used_max_30d": float(gas.max()) if gas.size else 0.0,
        "share_gas_over_1m_30d": float((gas > 1e6).mean()) if gas.size else 0.0,
        "gas_price_gwei_mean_30d": float(gp.mean()) if gp.size else np.nan,
        "fail_ratio_30d": float(np.mean([x.get("isError") == "1" for x in out30])) if out30 else 0.0,
        "n_failed_30d": sum(x.get("isError") == "1" for x in out30),
        "n_contracts_created": len(created), "n_contracts_created_30d": len(within(created, W30)),
        "creation_input_kb_max": max([len(x.get("input", "")) / 2048 for x in created], default=0.0),
        "hours_since_last_creation": (cutoff_ts - last_create) / 3600 if last_create else np.nan,
        "n_calls_to_own_contracts_30d": sum(x["to"].lower() in own for x in out30 if x.get("to")),
        "n_approvals_30d": sum(str(x.get("input", "")).startswith(SEL_APPROVE) for x in out30),
        "n_calls_to_victim_before": sum(x["to"].lower() in victims for x in out_ if x.get("to")),
        "eth_in_30d": sum(int(x["value"]) for x in within(in_, W30) + within(in_int, W30)) / 1e18,
        "eth_out_30d": sum(int(x["value"]) for x in out30) / 1e18,
        "hours_since_first_funding": (cutoff_ts - fund_events[0][0]) / 3600 if fund_events else np.nan,
        "funded_by_mixer": int(any(s in tornado for _, s, _ in fund_events)),
        "first_funding_is_internal": int(fund_events[0][2] == "internal") if fund_events else 0,
        "hours_since_last_activity": (cutoff_ts - max(all_ts)) / 3600 if all_ts else np.nan,
    }
    audit = {"max_event_ts_used": max(all_ts) if all_ts else None, "n_events_used": len(all_ts),
             "first_funder": fund_events[0][1] if fund_events else "",
             "n_out_fetched": len(out_)}
    return f, audit


NEVER = 1e5    # hours (~11 years) = "never happened before the cutoff"


def prepare_features(D):
    """Per-row transformations only (uses no statistics of other rows -> no cross-row leakage)."""
    D = D.copy()
    D["has_created_contract"] = (D["n_contracts_created"].fillna(0) > 0).astype(int)
    D["hours_since_last_creation_f"] = D["hours_since_last_creation"].fillna(NEVER)
    D["hours_since_first_funding_f"] = D["hours_since_first_funding"].fillna(NEVER)
    return D
