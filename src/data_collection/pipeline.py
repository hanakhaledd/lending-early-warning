# Source: written by notebook 01 and 07 (%%writefile pipeline.py); copied here unchanged.
"""
pipeline.py (final) - builds the pre-attack account dataset for
"Early Warning for DeFi Exploits: Supervised Detection of Pre-Attack Account Behaviour in Lending
 Protocols Using Cross-Protocol Holdout Evaluation".

Unit of observation
-------------------
One row = one EOA (wallet) that is ABOUT TO send a transaction to a lending protocol (the "anchor
transaction"), described ONLY by its on-chain history strictly before a prediction cutoff.

  label 1 : an ORIGINAL attacker EOA of a verified DeFiHackLabs lending incident;
            anchor = the first attack transaction of that incident.
  label 0 : an EOA that sent a successful transaction to the same victim lending contracts in the
            90 days before the attack and is not linked to any known attack;
            anchor = one of its own normal transactions to those contracts.

cutoff = anchor time - horizon (0h = the block before the anchor; 1h, 6h, 24h).
Nothing at or after the cutoff is used as a feature. The attack tx only defines the label.
"""
import json, os, time, hashlib, random
from urllib.parse import urlparse
import requests
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# 0. constants
# --------------------------------------------------------------------------------------
CHAIN_IDS = {"mainnet": 1, "bsc": 56, "base": 8453, "arbitrum": 42161, "polygon": 137,
             "avalanche": 43114, "optimism": 10, "fantom": 250, "linea": 59144,
             "gnosis": 100, "blast": 81457, "zksync": 324, "mantle": 5000,
             "hyperevm": 999, "citrea": 4114}

# Free fallbacks with an Etherscan-compatible API, tried when Etherscan's free tier refuses a
# chain. Each one is optional: if it fails, the chain is skipped and reported.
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

# Tornado Cash pools (privacy mixer) - used for the "funded by mixer" feature.
TORNADO = {
    1: {"0x12d66f87a04a9e220743712ce6d9bb1b5616b8fc",   # 0.1 ETH
        "0x47ce0c6ed5b0ce3d3a51fdb1c52dc66a7c3c2936",   # 1 ETH
        "0x910cbd523d972eb0a6f4cae4618ad62622b39dbf",   # 10 ETH
        "0xa160cdab225685da1d56aa342ad8841c3b53f291",   # 100 ETH
        "0xd90e2f925da726b50c4ed8d0fb90ad053324f31b"},  # router
    56: {"0x84443cfd09a48af6ef360c6976c5392ac5023a1f", "0xd47438c816c9e7f2e2888e060936a499af9582b3",
         "0x330bdfade01ee9bf63c209ee33102dd334618e0a", "0x1e34a77868e19a6647b1f2f47b51ed72dede95dd"},
}
MIXERS = set().union(*TORNADO.values())
SEL_APPROVE = "0x095ea7b3"

# Accounts that DeFiHackLabs documents as NOT the original attacker of an incident (MEV front-
# runners / whitehats that copied an exploit). They are kept out of label 1 in the primary dataset
# and saved separately for a robustness check.
KNOWN_NON_ORIGINAL = {
    "0xc0ffeebabe5d496b2dde509f9fa189c25cf29671": (
        "c0ffeebabe.eth - MEV searcher/front-runner. DeFiHackLabs PoC notes: WiseLending 2023-10 "
        "'Attacker : c0ffeebabe.eth (wihtehat)'; BlueberryProtocol 2024-02 '(whitehat)'; BiFi 2026-10 "
        "'Front-runner ... (MEV bot c0ffeebabe.eth, took the profit)'; SecuredFi 2026-09 'MEV searcher "
        "\"coffeebabe\" ... who replayed the original attacker's revealed strategy'."),
}
ROLE_WORDS = ["whitehat", "white hat", "wihtehat", "front-run", "frontrun", "front run", "mev bot",
              "mev searcher", "copycat", "rescue"]

def keccak_topic(sig):
    from Crypto.Hash import keccak
    k = keccak.new(digest_bits=256); k.update(sig.encode()); return "0x" + k.hexdigest()

# Lending-market events (Compound v2 / Aave v2-v3 / Abracadabra). A contract emitting one of these
# inside the attack tx is a lending market hit by the attack -> victim contract.
# Compound's Mint(address,uint256,uint256) is NOT used: Uniswap V2 pairs emit the same signature.
LENDING_EVENTS = [
    "Redeem(address,uint256,uint256)", "Borrow(address,uint256,uint256,uint256)",
    "RepayBorrow(address,address,uint256,uint256,uint256)",
    "LiquidateBorrow(address,address,uint256,address,uint256)",
    "Deposit(address,address,address,uint256,uint16)",
    "Borrow(address,address,address,uint256,uint256,uint256,uint16)",
    "Repay(address,address,address,uint256)", "Withdraw(address,address,address,uint256)",
    "LiquidationCall(address,address,address,uint256,uint256,address,bool)",
    "Supply(address,address,address,uint256,uint16)",
    "Borrow(address,address,address,uint256,uint8,uint256,uint16)",
    "Repay(address,address,address,uint256,bool)",
    "LogBorrow(address,address,uint256,uint256)", "LogAddCollateral(address,address,uint256)",
    "LogRepay(address,address,uint256,uint256)", "LogRemoveCollateral(address,address,uint256)",
]
# Standard events of tokens, DEX pools, WETH and flash-loan providers: a contract emitting ONLY
# these is not the lending protocol (used by the victim fallback).
COMMON_EVENTS = [
    "Transfer(address,address,uint256)", "Approval(address,address,uint256)", "Sync(uint112,uint112)",
    "Swap(address,uint256,uint256,uint256,uint256,address)",
    "Swap(address,address,int256,int256,uint160,uint128,int24)",
    "Mint(address,uint256,uint256)", "Burn(address,uint256,uint256,address)",
    "Deposit(address,uint256)", "Withdrawal(address,uint256)",
    "FlashLoan(address,address,address,uint256,uint256,uint16)",
    "FlashLoan(address,address,address,uint256,uint8,uint256,uint16)",
    "FlashLoan(address,address,uint256,uint256)", "Flash(address,address,uint256,uint256,uint256,uint256)",
]
# Big pools attackers only BORROW from inside the attack tx -> never a victim.
FLASH_LIQUIDITY_POOLS = {
    "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9",   # Aave V2 LendingPool (Ethereum)
    "0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2",   # Aave V3 Pool (Ethereum)
    "0x794a61358d6845594f94dc1db02a252b5b4814ad",   # Aave V3 Pool (Arbitrum/Optimism/Polygon/Avalanche)
    "0xa238dd80c259a72e81d7e4664a9801593f98d1c5",   # Aave V3 Pool (Base)
    "0xba12222222228d8ba445958a75a0704d566bf2c8",   # Balancer V2 Vault (multi-chain)
}
def lending_topics(): return {keccak_topic(s): s for s in LENDING_EVENTS}
def common_topics(): return {keccak_topic(s) for s in COMMON_EVENTS}

class ChainUnavailable(Exception):
    pass

# --------------------------------------------------------------------------------------
# 1. API client: Etherscan V2 free key -> free fallbacks; disk cache; per-host rate limit
# --------------------------------------------------------------------------------------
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

# --------------------------------------------------------------------------------------
# 2. API helpers
# --------------------------------------------------------------------------------------
def hexint(x):
    if x is None or x == "": return None
    return int(x, 16) if isinstance(x, str) and x.startswith("0x") else int(x)

def get_tx(ex, chain, txh):
    """-> dict(block, from, to, logs[(address, topic0)], status) or None"""
    t = ex.call(chain, module="proxy", action="eth_getTransactionByHash", txhash=txh)
    if not t or not isinstance(t, dict): return None
    if isinstance(t.get("blockNumber"), str) and t["blockNumber"].startswith("0x"):
        rc = ex.call(chain, module="proxy", action="eth_getTransactionReceipt", txhash=txh) or {}
        logs = [(l["address"].lower(), (l.get("topics") or [None])[0]) for l in rc.get("logs", [])]
        return {"block": hexint(t["blockNumber"]), "from": t["from"].lower(),
                "to": (t.get("to") or "").lower(), "logs": logs,
                "status": hexint(rc.get("status")) if rc.get("status") else None}
    logs = [(l["address"].lower(), (l.get("topics") or [None])[0]) for l in t.get("logs", [])]
    return {"block": int(t["blockNumber"]), "from": t["from"].lower(), "to": (t.get("to") or "").lower(),
            "logs": logs, "status": 1 if str(t.get("success", "true")).lower() == "true" else 0}

def block_ts(ex, chain, block):
    r = ex.call(chain, module="block", action="getblockreward", blockno=str(block))
    return int(r["timeStamp"]) if isinstance(r, dict) and r.get("timeStamp") else None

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

# --------------------------------------------------------------------------------------
# 3. incidents: attack tx recovery, anchoring, attacker role
# --------------------------------------------------------------------------------------
def recover_attack_tx(ex, chain, fork_block, poc_addresses, scan_blocks=3, min_gas=500_000):
    """For incidents whose PoC lists no attack tx. The PoC forks the chain at the block before the
    attack, so the attack is normally in the next block(s). Scans fork_block+1..+scan_blocks and
    scores heavy, successful txs by how many PoC addresses they touch (event logs + 'to').
    AUTO-ACCEPT RULE: best score >= 3 AND best >= 2 x second best AND sender is an EOA.
    Returns (accepted_tx_or_None, top candidates)."""
    poc = {a.lower() for a in poc_addresses}
    cands = []
    for b in range(int(fork_block) + 1, int(fork_block) + 1 + scan_blocks):
        blk = ex.call(chain, module="proxy", action="eth_getBlockByNumber", tag=hex(b), boolean="true")
        txs = blk.get("transactions", []) if isinstance(blk, dict) else []
        for t in txs:
            if (hexint(t.get("gas")) or 0) < min_gas: continue
            rc = ex.call(chain, module="proxy", action="eth_getTransactionReceipt", txhash=t["hash"]) or {}
            if hexint(rc.get("status") or "0x0") != 1: continue
            touched = {l["address"].lower() for l in rc.get("logs", [])}
            score = len(touched & poc) + int((t.get("to") or "").lower() in poc)
            cands.append({"score": score, "tx": t["hash"], "block": b, "from": t["from"].lower()})
    cands.sort(key=lambda c: -c["score"])
    if cands and cands[0]["score"] >= 3 and \
            (len(cands) == 1 or cands[0]["score"] >= 2 * max(cands[1]["score"], 1)) and \
            is_eoa(ex, chain, cands[0]["from"], cands[0]["block"]):
        return cands[0]["tx"], cands[:3]
    return None, cands[:3]

def attacker_role(address, role_notes):
    """'original' unless the account is documented as a front-runner / whitehat / copycat."""
    a = address.lower()
    if a in KNOWN_NON_ORIGINAL:
        return "frontrunner_or_whitehat", KNOWN_NON_ORIGINAL[a]
    for note in str(role_notes or "").split(" || "):
        low = note.lower()
        if any(k in low for k in ROLE_WORDS) and (a in low or a[:12] in low):
            return "frontrunner_or_whitehat", note
    return "original", ""

def anchor_incident(ex, inc, topics, common):
    """Resolve the first attack tx (block/time), attacker EOAs + their role, attack contracts and the
    victim lending contracts of one incident."""
    out = {"incident_id": inc["incident_id"], "ok": False, "reason": ""}
    chain = inc["chain"]
    txs = [t for t in str(inc.get("attack_txs") or "").split("|") if t.startswith("0x")]
    infos = []
    for t in txs:
        try: i = get_tx(ex, chain, t)
        except ChainUnavailable:
            out["reason"] = "chain not available on free APIs"; return out
        if i: i["hash"] = t; infos.append(i)
    if not infos:
        out["reason"] = "no resolvable attack tx"; return out
    infos.sort(key=lambda i: i["block"])
    first = infos[0]
    fb = inc.get("fork_block")
    if fb not in (None, "", "nan") and not pd.isna(fb) and first["block"] < int(float(fb)):
        out["reason"] = f"attack tx block {first['block']} is before the PoC fork block {fb}"; return out
    a_block = first["block"]; a_ts = block_ts(ex, chain, a_block)
    if a_ts is None:
        out["reason"] = "could not read the attack block time"; return out
    cands = [a for a in str(inc.get("attacker_eoas") or "").split("|") if a.startswith("0x")]
    cands += [i["from"] for i in infos]
    eoas = [a for a in dict.fromkeys(cands) if is_eoa(ex, chain, a, a_block)]
    roles = {a: attacker_role(a, inc.get("role_notes")) for a in eoas}
    ctr = [a for a in str(inc.get("attack_contracts") or "").split("|") if a.startswith("0x")]
    for i in infos:
        if i["to"]:
            try:
                cc = ex.call(chain, module="contract", action="getcontractcreation",
                             contractaddresses=i["to"]) or []
                if cc and isinstance(cc, list) and cc[0].get("contractCreator", "").lower() in eoas:
                    ctr.append(i["to"])
            except Exception:          # optional detail: never lose an incident because of it
                pass
    vict = [addr for i in infos for addr, t0 in i["logs"] if t0 in topics]
    vict += [a for a in str(inc.get("vulnerable_contracts") or "").split("|") if a.startswith("0x")]
    vict = [v for v in dict.fromkeys(vict) if v not in eoas and v not in ctr and v not in FLASH_LIQUIDITY_POOLS]
    vsrc = "lending_events_or_poc" if vict else ""
    if not vict:
        vict = list(dict.fromkeys(addr for i in infos for addr, t0 in i["logs"]
                                  if t0 and t0 not in common and addr not in eoas and addr not in ctr
                                  and addr not in FLASH_LIQUIDITY_POOLS))
        vsrc = "fallback_nonstandard_events" if vict else "none"
    out.update({"ok": bool(eoas), "reason": "" if eoas else "no attacker EOA could be verified",
                "chain": chain, "chain_id": CHAIN_IDS[chain], "anchor_tx": first["hash"],
                "anchor_block": a_block, "anchor_ts": a_ts,
                "attack_txs": "|".join(i["hash"] for i in infos),
                "attacker_eoas": "|".join(eoas),
                "attacker_roles": "|".join(roles[a][0] for a in eoas),
                "role_evidence": " || ".join(roles[a][1] for a in eoas if roles[a][1]),
                "attack_contracts": "|".join(dict.fromkeys(ctr)),
                "victim_contracts": "|".join(vict), "victim_source": vsrc})
    return out

# --------------------------------------------------------------------------------------
# 4. normal users (label 0)
# --------------------------------------------------------------------------------------
def sample_negatives(ex, chain, victims, a_block, a_ts, exclude, k=10, lookback_days=90, seed=0, verbose=True):
    """Normal users of the victim lending contracts in the lookback window before the attack.
    Source 1: EOAs that sent a successful tx directly to a victim contract.
    Source 2 (if source 1 gives < k): accounts whose tokens moved INTO a victim contract
              (deposits/repayments, also via routers), each verified to be an EOA."""
    start = block_by_ts(ex, chain, a_ts - lookback_days * 86400) or max(0, a_block - 200000)
    exclude = set(exclude) | set(victims) | {"0x0000000000000000000000000000000000000000"}
    pool, src = {}, {}
    for v in victims:
        rows, _, _ = account_list(ex, chain, "txlist", v, start, a_block - 1)
        for x in rows:
            if x.get("isError") == "1" or (x.get("to") or "").lower() != v: continue
            f = x["from"].lower()
            if f in exclude: continue
            pool.setdefault(f, []).append(x); src[f] = "direct"
    n_direct = len(pool)
    if len(pool) < k:
        for v in victims:
            rows, _, _ = account_list(ex, chain, "tokentx", v, start, a_block - 1)
            for x in rows:
                if (x.get("to") or "").lower() != v: continue
                f = x["from"].lower()
                if f in exclude or src.get(f) == "direct": continue
                pool.setdefault(f, []).append(x); src.setdefault(f, "token")
    rnd = random.Random(seed)
    accts = sorted(pool); rnd.shuffle(accts)
    picks, rejected = [], 0
    for acc in accts:
        if len(picks) >= k: break
        if src[acc] == "token" and not is_eoa(ex, chain, acc, a_block):
            rejected += 1; continue
        x = rnd.choice(sorted(pool[acc], key=lambda r: (int(r["blockNumber"]), r.get("hash", ""))))
        picks.append({"account": acc, "anchor_tx": x["hash"], "anchor_block": int(x["blockNumber"]),
                      "anchor_ts": int(x["timeStamp"]), "neg_source": src[acc]})
    if verbose:
        print(f"   victims={len(victims)} direct users={n_direct} token-flow users={len(pool)-n_direct} "
              f"contracts skipped={rejected} -> normal wallets picked={len(picks)}")
    return picks, len(pool)

# --------------------------------------------------------------------------------------
# 5. features (strictly before the cutoff)
# --------------------------------------------------------------------------------------
FEATURES = [
    "account_age_days", "n_out_total", "n_out_30d", "n_out_7d", "n_out_24h", "n_out_1h",
    "n_in_30d", "n_internal_in_30d", "n_token_tx_30d", "n_distinct_tokens_30d",
    "n_distinct_to_30d", "iat_median_min_30d", "iat_min_min_30d", "burstiness_30d",
    "gas_used_mean_30d", "gas_used_max_30d", "share_gas_over_1m_30d", "gas_price_gwei_mean_30d",
    "fail_ratio_30d", "n_failed_30d", "n_contracts_created", "n_contracts_created_30d",
    "creation_input_kb_max", "hours_since_last_creation", "n_calls_to_own_contracts_30d",
    "n_approvals_30d", "n_calls_to_victim_before", "eth_in_30d", "eth_out_30d",
    "hours_since_first_funding", "funded_by_mixer", "first_funding_is_internal",
    "hours_since_last_activity",
]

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

def account_rows(ex, chain, chain_id, acct, anchor_block, anchor_ts, anchor_hash, victims,
                 horizons_h=(0, 1, 6, 24), forbid_hashes=()):
    """Fetch the history up to anchor_block-1 once, then cut at each horizon."""
    end = anchor_block - 1
    txs, tr1, e1 = account_list(ex, chain, "txlist", acct, 0, end)
    itxs, tr2, e2 = account_list(ex, chain, "txlistinternal", acct, 0, end)
    ttxs, tr3, e3 = account_list(ex, chain, "tokentx", acct, 0, end)
    first_ts = first_tx_ts(ex, chain, acct, end)            # exact, even for very active accounts
    forbid = {h.lower() for h in forbid_hashes} | {anchor_hash.lower()}
    rows = []
    for h in horizons_h:
        cutoff_ts = anchor_ts - 1 if h == 0 else anchor_ts - int(h * 3600)
        keep = lambda L: [x for x in L if int(x["timeStamp"]) <= cutoff_ts and int(x["blockNumber"]) <= end
                          and x.get("hash", "").lower() not in forbid]
        T, I, K = keep(txs), keep(itxs), keep(ttxs)
        base = {"horizon_h": h, "cutoff_ts": cutoff_ts, "fetch_error": int(e1 or e2 or e3),
                "history_truncated": int(tr1 or tr2 or tr3)}
        if not (T or I or K):
            rows.append({**base, "observable": 0}); continue
        f, audit = build_features(acct, cutoff_ts, T, I, K,
                                  first_ts if first_ts and first_ts <= cutoff_ts else None,
                                  set(victims), chain_id)
        rows.append({**base, "observable": 1, **f, **audit})
    return rows

# --------------------------------------------------------------------------------------
# 6. model-ready features (leakage-aware)
# --------------------------------------------------------------------------------------
NEVER = 1e5    # hours (~11 years) = "never happened before the cutoff"

# Primary model features. Excluded on purpose:
#  - gas_price_rel_incident (earlier version): used the median of labelled normal users of the same
#    incident = information from other (possibly held-out) observations, not available at prediction.
#  - gas_price_gwei_mean_30d: absolute gas price mostly encodes the YEAR, not behaviour.
#  - hours_since_last_creation / hours_since_first_funding: replaced by *_f versions without NaN.
MODEL_FEATURES = [f for f in FEATURES if f not in ("gas_price_gwei_mean_30d", "hours_since_last_creation",
                                                   "hours_since_first_funding")] + [
    "has_created_contract", "hours_since_last_creation_f", "hours_since_first_funding_f"]

def prepare_features(D):
    """Per-row transformations only (uses no statistics of other rows -> no cross-row leakage)."""
    D = D.copy()
    D["has_created_contract"] = (D["n_contracts_created"].fillna(0) > 0).astype(int)
    D["hours_since_last_creation_f"] = D["hours_since_last_creation"].fillna(NEVER)
    D["hours_since_first_funding_f"] = D["hours_since_first_funding"].fillna(NEVER)
    return D

# --------------------------------------------------------------------------------------
# 7. repeated identities -> identity groups (for leakage-safe splitting)
# --------------------------------------------------------------------------------------
def identity_groups(D):
    """Union-find over accounts. Rows share an identity group when
      (a) they are the same account (in any incident / protocol / role), or
      (b) they are attacker accounts of the same incident, or
      (c) an attacker account was first funded by another attacker account, or
      (d) attacker accounts of DIFFERENT incidents share the same first funder
          (mixers excluded: a mixer hides identity, it does not reveal it).
    Returns (Series account -> group id per row, DataFrame of links with reasons)."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b): parent[find(a)] = find(b)
    links = []
    for a in D.account.unique(): find(a)
    att = D[D.label == 1]
    for inc_id, g in att.groupby("incident_id"):
        accs = list(g.account.unique())
        for b in accs[1:]:
            union(accs[0], b); links.append((accs[0], b, f"attackers of the same incident {inc_id}"))
    ff = att[att.first_funder.fillna("") != ""].groupby("account").first_funder.first()
    att_set = set(att.account)
    for acc, fu in ff.items():
        if fu in att_set and fu != acc:
            union(acc, fu); links.append((acc, fu, "first funded by another attacker account"))
    for fu, accs in ff[~ff.isin(MIXERS)].groupby(ff[~ff.isin(MIXERS)]):
        accs = list(accs.index)
        if len(accs) > 1 and att[att.account.isin(accs)].incident_id.nunique() > 1:
            for b in accs[1:]:
                union(accs[0], b); links.append((accs[0], b, f"same first funder {fu}"))
    multi = D.groupby("account").incident_id.nunique()
    for acc in multi[multi > 1].index:
        links.append((acc, acc, f"same account appears in {multi[acc]} incidents"))
    roots = {a: find(a) for a in D.account.unique()}
    ids = {r: f"G{i:04d}" for i, r in enumerate(sorted(set(roots.values())))}
    return D.account.map(lambda a: ids[roots[a]]), pd.DataFrame(links, columns=["account", "linked_to", "reason"])
