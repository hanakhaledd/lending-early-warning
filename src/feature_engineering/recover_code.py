# Source: written by notebook 05 and 07 (%%writefile recover_code.py); copied here unchanged.
"""
recover_code.py - recover the code of contracts that later deleted themselves (SELFDESTRUCT), for
"Early Warning for DeFi Exploits: Supervised Detection of Pre-Attack Account Behaviour in Lending
 Protocols Using Cross-Protocol Holdout Evaluation" (extra check).

Why the code was missing
  The contract-code notebook reads the code of a factory-created contract with eth_getCode at the latest
  block. A contract that deleted itself has no code there any more, so it was left out.

Where the code still is
  The blockchain keeps the creation of every contract. Three free sources are tried, in this order:
    1. Etherscan "getcontractcreation": returns the creation record, including the creation bytecode,
       also for contracts created inside another contract (factory). The record's transaction must be the
       same transaction the contract-code notebook found, otherwise it is rejected.
    2. Blockscout "raw-trace" of that same transaction: the CREATE step holds the creation code ("init").
    3. eth_getCode at the block in which the contract was created (works where the free node keeps old
       state).
  The creation bytecode contains the contract's runtime code, which is what the code signals look for.
  For direct deployments the contract-code notebook already used the creation code, so the recovered code
  is read the same way.

Leakage
  Only contracts that the contract-code notebook already found (all created before the anchor block) are
  looked up. Nothing about the attack or later events is used: the creation code is fixed at creation.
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
