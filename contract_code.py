"""
contract_code.py - live scanner of the Lending Early Warning dashboard.
Find the contracts a wallet deployed, read their bytecode and build the 13 contract-code features.
"""
import json, os, time, hashlib
from urllib.parse import urlparse
import requests
import numpy as np
import pandas as pd


SELECTORS = {
    'flash': {
        '0xab9c4b5d': 'flashLoan(address,address[],uint256[],uint256[],address,bytes,uint16)',
        '0x42b0b77c': 'flashLoanSimple(address,address,uint256,bytes,uint16)',
        '0x920f5c84': 'executeOperation(address[],uint256[],uint256[],address,bytes)',
        '0x1b11d0ff': 'executeOperation(address,uint256,uint256,address,bytes)',
        '0xee872558': 'executeOperation(address,uint256,uint256,bytes)',
        '0x5cffe9de': 'flashLoan(address,address,uint256,bytes)',
        '0x23e30c8b': 'onFlashLoan(address,address,uint256,uint256,bytes)',
        '0x5c38449e': 'flashLoan(address,address[],uint256[],bytes)',
        '0xf04f2707': 'receiveFlashLoan(address[],uint256[],uint256[],bytes)',
        '0x490e6cbc': 'flash(address,uint256,uint256,bytes)',
        '0xe9cbafb0': 'uniswapV3FlashCallback(uint256,uint256,bytes)',
        '0x10d1e85c': 'uniswapV2Call(address,uint256,uint256,bytes)',
        '0x84800812': 'pancakeCall(address,uint256,uint256,bytes)',
        '0x8b418713': 'callFunction(address,(address,uint256),bytes)',
        '0x31f57072': 'onMorphoFlashLoan(uint256,bytes)',
        '0xe0232b42': 'flashLoan(address,uint256,bytes)',
        '0xeb2021c3': 'DVMFlashLoanCall(address,uint256,uint256,bytes)',
        '0x7ed1f1dd': 'DPPFlashLoanCall(address,uint256,uint256,bytes)',
    },
    'lending': {
        '0xa0712d68': 'mint(uint256)',
        '0xdb006a75': 'redeem(uint256)',
        '0x852a12e3': 'redeemUnderlying(uint256)',
        '0xc5ebeaec': 'borrow(uint256)',
        '0x0e752702': 'repayBorrow(uint256)',
        '0x2608f818': 'repayBorrowBehalf(address,uint256)',
        '0xf5e3c462': 'liquidateBorrow(address,uint256,address)',
        '0xaae40a2a': 'liquidateBorrow(address,address)',
        '0xc2998238': 'enterMarkets(address[])',
        '0xede4edd0': 'exitMarket(address)',
        '0xe8eda9df': 'deposit(address,uint256,address,uint16)',
        '0x617ba037': 'supply(address,uint256,address,uint16)',
        '0xa415bcad': 'borrow(address,uint256,uint256,uint16,address)',
        '0x573ade81': 'repay(address,uint256,uint256,address)',
        '0x69328dec': 'withdraw(address,uint256,address)',
        '0x00a718a9': 'liquidationCall(address,address,address,uint256,bool)',
        '0x5ec88c79': 'getAccountLiquidity(address)',
        '0x17bfdfbc': 'borrowBalanceCurrent(address)',
        '0xbd6d894d': 'exchangeRateCurrent()',
        '0xa6afed95': 'accrueInterest()',
    },
    'swap': {
        '0x022c0d9f': 'swap(uint256,uint256,address,bytes)',
        '0x38ed1739': 'swapExactTokensForTokens(uint256,uint256,address[],address,uint256)',
        '0x8803dbee': 'swapTokensForExactTokens(uint256,uint256,address[],address,uint256)',
        '0x7ff36ab5': 'swapExactETHForTokens(uint256,address[],address,uint256)',
        '0x18cbafe5': 'swapExactTokensForETH(uint256,uint256,address[],address,uint256)',
        '0x5c11d795': 'swapExactTokensForTokensSupportingFeeOnTransferTokens(uint256,uint256,address[],address,uint256)',
        '0x414bf389': 'exactInputSingle((address,address,uint24,address,uint256,uint256,uint256,uint160))',
        '0x04e45aaf': 'exactInputSingle((address,address,uint24,address,uint256,uint256,uint160))',
        '0xc04b8d59': 'exactInput((bytes,address,uint256,uint256,uint256))',
        '0x128acb08': 'swap(address,bool,int256,uint160,bytes)',
        '0xfa461e33': 'uniswapV3SwapCallback(int256,int256,bytes)',
        '0x3df02124': 'exchange(int128,int128,uint256,uint256)',
        '0x5b41b908': 'exchange(uint256,uint256,uint256,uint256)',
        '0xa6417ed6': 'exchange_underlying(int128,int128,uint256,uint256)',
        '0xd06ca61f': 'getAmountsOut(uint256,address[])',
    },
    'oracle': {
        '0xfc57d4df': 'getUnderlyingPrice(address)',
        '0x0902f1ac': 'getReserves()',
        '0x50d25bcd': 'latestAnswer()',
        '0xfeaf968c': 'latestRoundData()',
        '0xb3596f07': 'getAssetPrice(address)',
        '0xbb7b8b80': 'get_virtual_price()',
        '0x41976e09': 'getPrice(address)',
        '0x3ddac953': 'consult(address,uint256)',
        '0x3850c7bd': 'slot0()',
    },
    'token': {
        '0xa9059cbb': 'transfer(address,uint256)',
        '0x23b872dd': 'transferFrom(address,address,uint256)',
        '0x095ea7b3': 'approve(address,uint256)',
        '0x70a08231': 'balanceOf(address)',
        '0xd0e30db0': 'deposit()',
        '0x2e1a7d4d': 'withdraw(uint256)',
    },
}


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


FACTORY_MIN_GAS = 500_000   # a transaction must use at least this much gas to be checked for factory deployments


FACTORY_MAX_TX = 20         # at most this many (most recent) such transactions are checked per account


def deployed_contracts(ex, chain, account, anchor_block, anchor_tx):
    """Contracts created by `account` in blocks before `anchor_block`.
    Direct: the account's own creation transactions (init code = the transaction input).
    Factory: contracts created inside the account's own heavy transactions (internal create/create2)."""
    a, end = account.lower(), anchor_block - 1
    txs, truncated, err = account_list(ex, chain, "txlist", a, 0, end)
    own = [x for x in txs if x["from"].lower() == a and int(x["blockNumber"]) <= end
           and x.get("hash", "").lower() != anchor_tx.lower()]
    out = []
    for x in own:
        if not x.get("to") and x.get("contractAddress"):   # same rule as the dataset's n_contracts_created
            ok = str(x.get("isError", "0")) == "0"        # a failed deployment leaves no code
            out.append({"contract": x["contractAddress"].lower(), "created_ts": int(x["timeStamp"]),
                        "created_block": int(x["blockNumber"]), "tx_hash": x["hash"].lower(), "via": "direct",
                        "ok": int(ok), "init_code": (x.get("input", "") or "") if ok else ""})
    heavy = sorted([x for x in own if x.get("to") and str(x.get("isError", "0")) == "0"
                    and int(x.get("gasUsed") or 0) >= FACTORY_MIN_GAS],
                   key=lambda x: -int(x["blockNumber"]))[:FACTORY_MAX_TX]
    n_checked = 0
    for x in heavy:
        r = ex.call(chain, module="account", action="txlistinternal", txhash=x["hash"]) or []
        n_checked += 1
        for it in r:
            typ = str(it.get("type", "")).lower()
            addr = (it.get("contractAddress") or "").lower()
            if addr and ("create" in typ or not it.get("to")) and str(it.get("isError", "0")) == "0":
                out.append({"contract": addr, "created_ts": int(x["timeStamp"]), "created_block": int(x["blockNumber"]),
                            "tx_hash": x["hash"].lower(), "via": "factory", "ok": 1, "init_code": ""})
    seen, uniq = set(), []
    for c in out:                                   # one row per contract (direct wins over factory)
        if c["contract"] in seen: continue
        seen.add(c["contract"]); uniq.append(c)
    return uniq, {"txs_read": len(txs), "history_truncated": int(truncated), "fetch_error": int(err),
                  "factory_tx_checked": n_checked}


def runtime_code(ex, chain, contract):
    """Deployed (runtime) bytecode. Used for factory-created contracts, whose init code is not in a transaction
    input. Returns '' when the code cannot be read (for example a contract that later self-destructed)."""
    r = ex.call(chain, module="proxy", action="eth_getCode", address=contract, tag="latest")
    return r if isinstance(r, str) and r.startswith("0x") and len(r) > 2 else ""


CALL_OPS = {0xF1: "CALL", 0xF2: "CALLCODE", 0xF4: "DELEGATECALL", 0xFA: "STATICCALL"}


OP_SELFDESTRUCT, OP_CREATE, OP_CREATE2 = 0xFF, 0xF0, 0xF5


SEL2GROUP = {s: g for g, d in SELECTORS.items() for s in d}


def disassemble(code_hex):
    """Walk the bytecode, skipping PUSH data. Returns opcode counts and the 4-byte constants it contains
    (PUSH4 operands, and PUSH32 operands that are a selector followed by zeros)."""
    h = code_hex[2:] if code_hex.startswith("0x") else code_hex
    try:
        b = bytes.fromhex(h)
    except ValueError:
        return {}, set()
    ops, consts, i = {}, set(), 0
    while i < len(b):
        op = b[i]
        if 0x60 <= op <= 0x7F:                           # PUSH1..PUSH32
            n = op - 0x5F
            data = b[i + 1:i + 1 + n]
            if n == 4 and len(data) == 4:
                consts.add("0x" + data.hex())
            elif n == 32 and len(data) == 32 and data[4:] == bytes(28):
                consts.add("0x" + data[:4].hex())
            i += 1 + n
            continue
        ops[op] = ops.get(op, 0) + 1
        i += 1
    return ops, consts


def contract_signals(code_hex):
    """Signals for ONE contract."""
    ops, consts = disassemble(code_hex)
    groups = {g: {s for s in consts if SEL2GROUP.get(s) == g} for g in SELECTORS}
    return {
        "kb": (len(code_hex) - 2) / 2048 if code_hex.startswith("0x") else len(code_hex) / 2048,
        "n_external_calls": sum(ops.get(o, 0) for o in CALL_OPS),
        "has_selfdestruct": int(ops.get(OP_SELFDESTRUCT, 0) > 0),
        "has_create": int(ops.get(OP_CREATE, 0) + ops.get(OP_CREATE2, 0) > 0),
        "n_flash": len(groups["flash"]), "n_lending": len(groups["lending"]), "n_swap": len(groups["swap"]),
        "n_oracle": len(groups["oracle"]), "n_token": len(groups["token"]),
        "n_selectors": len(consts),
    }


CODE_FEATURES = [
    "code_n_contracts",        # contracts with readable code deployed before the cutoff
    "code_kb_max",             # size of the largest one (KB)
    "code_calls_max",          # most external calls (CALL/STATICCALL/DELEGATECALL) in one contract
    "code_has_flashloan",      # any contract uses a flash-loan function or callback
    "code_n_flash_max",        # number of different flash-loan functions in one contract
    "code_has_lending",        # any contract calls lending functions (mint, borrow, redeem, liquidate ...)
    "code_n_lending_max",
    "code_has_swap",           # any contract swaps on a DEX
    "code_has_oracle",         # any contract reads prices or reserves
    "code_n_categories_max",   # how many of flash / lending / swap / oracle appear together in one contract
    "code_has_selfdestruct",   # any contract can delete itself
    "code_has_create",         # any contract deploys further contracts
    "code_selectors_max",      # most distinct 4-byte function codes in one contract
]


def account_code_features(contracts, cutoff_ts):
    """Aggregate the signals of the contracts created at or before cutoff_ts. Accounts without such contracts
    get zeros (not missing), so missingness can never carry information."""
    c = [x for x in contracts if x["created_ts"] <= cutoff_ts and x.get("signals")]
    if not c:
        return {f: 0.0 for f in CODE_FEATURES}
    s = [x["signals"] for x in c]
    cats = [sum(int(z[k] > 0) for k in ("n_flash", "n_lending", "n_swap", "n_oracle")) for z in s]
    return {
        "code_n_contracts": float(len(c)),
        "code_kb_max": max(z["kb"] for z in s),
        "code_calls_max": float(max(z["n_external_calls"] for z in s)),
        "code_has_flashloan": float(any(z["n_flash"] > 0 for z in s)),
        "code_n_flash_max": float(max(z["n_flash"] for z in s)),
        "code_has_lending": float(any(z["n_lending"] > 0 for z in s)),
        "code_n_lending_max": float(max(z["n_lending"] for z in s)),
        "code_has_swap": float(any(z["n_swap"] > 0 for z in s)),
        "code_has_oracle": float(any(z["n_oracle"] > 0 for z in s)),
        "code_n_categories_max": float(max(cats)),
        "code_has_selfdestruct": float(any(z["has_selfdestruct"] for z in s)),
        "code_has_create": float(any(z["has_create"] for z in s)),
        "code_selectors_max": float(max(z["n_selectors"] for z in s)),
    }
