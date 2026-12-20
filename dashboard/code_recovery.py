"""
code_recovery.py - live scanner of the Lending Early Warning dashboard.
Recover the code of contracts that later deleted themselves (self-destruct), from their creation record.
"""
import requests


BLOCKSCOUT_V2 = {"mainnet": "https://eth.blockscout.com", "arbitrum": "https://arbitrum.blockscout.com",
                 "polygon": "https://polygon.blockscout.com"}


def _hex(x):
    return isinstance(x, str) and x.startswith("0x") and len(x) > 2


def from_creation_record(ex, chain, contracts):
    """{contract: (code, tx_hash)} from Etherscan getcontractcreation (at most 5 addresses per call)."""
    out = {}
    for i in range(0, len(contracts), 5):
        r = ex.call(chain, module="contract", action="getcontractcreation", contractaddresses=",".join(contracts[i:i + 5]))
        for x in r if isinstance(r, list) else []:
            if isinstance(x, dict) and x.get("contractAddress") and _hex(x.get("creationBytecode")):
                out[x["contractAddress"].lower()] = (x["creationBytecode"], (x.get("txHash") or "").lower())
    return out


def from_raw_trace(chain, tx_hash, contract, timeout=45):
    """Creation code of `contract` from the Blockscout raw trace of the transaction that created it."""
    base = BLOCKSCOUT_V2.get(chain)
    if not base:
        return ""
    try:
        j = requests.get(f"{base}/api/v2/transactions/{tx_hash}/raw-trace", timeout=timeout).json()
    except Exception:
        return ""
    for t in j if isinstance(j, list) else []:
        res, act = t.get("result") or {}, t.get("action") or {}
        if str(t.get("type", "")).lower().startswith("create") and (res.get("address") or "").lower() == contract:
            return act.get("init") if _hex(act.get("init")) else (res.get("code") if _hex(res.get("code")) else "")
    return ""


def from_old_state(ex, chain, contract, block):
    """eth_getCode at the creation block (needs a node that keeps old state)."""
    try:
        r = ex.call(chain, module="proxy", action="eth_getCode", address=contract, tag=hex(int(block)))
    except Exception:
        return ""
    return r if _hex(r) else ""


def recover(ex, chain, rows):
    """rows: dicts with contract, tx_hash, created_block. Returns {contract: (code, source)}; '' if not found."""
    rec = from_creation_record(ex, chain, [r["contract"] for r in rows])
    out = {}
    for r in rows:
        c, txh = r["contract"], r["tx_hash"].lower()
        code, src = "", "not found"
        if c in rec:
            if rec[c][1] == txh:
                code, src = rec[c][0], "creation record (Etherscan)"
            else:
                src = "creation record rejected: different transaction"
        if not code:
            code = from_raw_trace(chain, txh, c)
            if code: src = "raw trace (Blockscout)"
        if not code:
            code = from_old_state(ex, chain, c, r["created_block"])
            if code: src = "code at the creation block"
        out[c] = (code, src)
    return out
