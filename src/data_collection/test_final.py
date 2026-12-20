# Source: written by notebook 01 (%%writefile test_final.py); copied here unchanged.
"""Offline tests of pipeline.py (final) with a fake blockchain - no network needed.
Must print ALL TESTS PASSED."""
import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import pipeline as P

T = 1_700_000_000                                  # attack time
BT = lambda ts: (ts - 1_600_000_000) // 12        # block number from time (12 s blocks)
ATT, ACON, VICT, USER = "0xa" + "1" * 39, "0xc" + "1" * 39, "0xb" + "1" * 39, "0xd" + "1" * 39
BOT = "0xc0ffeebabe5d496b2dde509f9fa189c25cf29671"
PAIR, AAVE = "0x9" + "9" * 39, "0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2"
TORN = "0x910cbd523d972eb0a6f4cae4618ad62622b39dbf"
ATTACK_TX = "0x" + "aa" * 32
topic = P.keccak_topic

def tx(h, ts, frm, to, value=0, gas=50000, err="0", ca="", inp="0x", nonce=0):
    return {"hash": h, "timeStamp": str(ts), "blockNumber": str(BT(ts)), "from": frm, "to": to,
            "value": str(value), "gasUsed": str(gas), "gasPrice": str(30 * 10**9), "isError": err,
            "contractAddress": ca, "input": inp, "nonce": str(nonce)}

DATA = {
  ("txlist", ATT): [
     tx("0x01", T - 3*86400, ATT, "0xe"+"0"*39, nonce=0),
     tx("0x02", T - 86400, ATT, "", gas=2_500_000, ca=ACON, inp="0x"+"60"*3000, nonce=1),   # deploy
     tx("0x03", T - 2*3600, ATT, ACON, gas=1_200_000, err="1", nonce=2),                     # failed test
     tx("0x04", T - 30*60, ATT, ACON, gas=1_300_000, nonce=3),                               # test call
     tx(ATTACK_TX, T, ATT, ACON, gas=5_000_000, nonce=4),                                    # ATTACK
     tx("0x06", T + 600, ATT, "0xe"+"0"*39, value=10**20, nonce=5)],                         # after attack
  ("txlistinternal", ATT): [tx("0x07", T - 4*86400, TORN, ATT, value=10**17)],               # mixer funding
  ("tokentx", ATT): [dict(tx("0x08", T + 60, ACON, ATT, value=10**24), contractAddress="0xf"+"0"*39)],
  ("txlist", USER): [tx(f"0x1{i:02d}", T - 400*86400 + i*86400*4, USER, VICT, nonce=i) for i in range(100)]
                    + [tx("0x2aa", T - 5*86400, "0xe"+"0"*39, USER, value=5*10**18)],
  ("txlist", VICT): [tx(f"0x1{i:02d}", T - 400*86400 + i*86400*4, USER, VICT, nonce=i) for i in range(100)]
                    + [tx(ATTACK_TX, T, ATT, ACON)],
  ("txlist", BOT): [tx(f"0x5{i:03d}", T - 900*86400 + i*3600, BOT, "0xe"+"0"*39, nonce=i) for i in range(50)],
}
RECEIPT_LOGS = [{"address": VICT, "topics": [topic("Borrow(address,uint256,uint256,uint256)")]},
                {"address": PAIR, "topics": [topic("Mint(address,uint256,uint256)")]},          # DEX pair trap
                {"address": AAVE, "topics": [topic("Borrow(address,address,address,uint256,uint8,uint256,uint16)")]}]

class FakeEx:
    def call(self, chain, **p):
        a, m = p.get("action"), p.get("module")
        if a == "eth_getTransactionByHash":
            return {"blockNumber": hex(BT(T)), "from": ATT, "to": ACON}
        if a == "eth_getTransactionReceipt":
            if p["txhash"] == "0xheavy": return {"status": "0x1", "logs": [{"address": VICT}, {"address": ACON}, {"address": "0x1"*1}], "gasUsed": "0x1"}
            if p["txhash"] == "0xlight": return {"status": "0x1", "logs": [{"address": PAIR}], "gasUsed": "0x1"}
            return {"status": "0x1", "logs": RECEIPT_LOGS}
        if a == "eth_getBlockByNumber":
            if int(p["tag"], 16) == BT(T):
                return {"transactions": [{"hash": "0xheavy", "gas": hex(900_000), "from": ATT, "to": ACON},
                                         {"hash": "0xlight", "gas": hex(900_000), "from": USER, "to": PAIR},
                                         {"hash": "0xtiny", "gas": hex(21_000), "from": USER, "to": PAIR}]}
            return {"transactions": []}
        if a == "getblockreward": return {"timeStamp": str(T if int(p["blockno"]) == BT(T) else 0)}
        if a == "getblocknobytime": return str(BT(int(p["timestamp"])))
        if a == "getcontractcreation": return [{"contractAddress": ACON, "contractCreator": ATT}]
        if m == "account":
            rows = DATA.get((a, p["address"]), [])
            s, e = int(p["startblock"]), int(p["endblock"])
            rows = [r for r in rows if s <= int(r["blockNumber"]) <= e]
            rows.sort(key=lambda r: int(r["blockNumber"]), reverse=p.get("sort") == "desc")
            return rows[: int(p["offset"])]
        raise KeyError(p)

ex, tops, common = FakeEx(), P.lending_topics(), P.common_topics()

# 1. anchoring: victim = lending market only (no DEX pair, no Aave flash pool); role = original
inc = {"incident_id": "TEST", "chain": "mainnet", "attack_txs": ATTACK_TX, "fork_block": BT(T) - 1,
       "attacker_eoas": ATT, "attack_contracts": "", "vulnerable_contracts": "", "role_notes": ""}
a = P.anchor_incident(ex, inc, tops, common)
assert a["ok"] and a["victim_contracts"] == VICT and a["attack_contracts"] == ACON and a["attacker_roles"] == "original", a
print("1 anchoring + victim detection: OK")

# 2. attacker role: documented front-runner and note-based detection
assert P.attacker_role(BOT, "")[0] == "frontrunner_or_whitehat"
assert P.attacker_role("0x7c78a049fff71609990017b58a959e926e6ec4c6", "Front-runner : " + BOT)[0] == "original"
assert P.attacker_role("0x1234567890abcdef1234567890abcdef12345678",
                       "// Attacker : 0x1234567890ab... (whitehat rescue)")[0] == "frontrunner_or_whitehat"
print("2 attacker role verification: OK")

# 3. attack-tx recovery from the fork block: heavy tx touching 3 PoC addresses is accepted
acc, cands = P.recover_attack_tx(ex, "mainnet", BT(T) - 1, [VICT, ACON, "0x1"], scan_blocks=1)
assert acc == "0xheavy", (acc, cands)
acc2, _ = P.recover_attack_tx(ex, "mainnet", BT(T) - 1, [PAIR], scan_blocks=1)
assert acc2 is None                                   # weak evidence -> not accepted
print("3 attack-tx recovery rule: OK")

# 4. features never use the attack or anything after it, at every horizon
rows = P.account_rows(ex, "mainnet", 1, ATT, a["anchor_block"], a["anchor_ts"], a["anchor_tx"], [VICT],
                      forbid_hashes=[ATTACK_TX])
for r in rows:
    assert r["max_event_ts_used"] <= r["cutoff_ts"] < a["anchor_ts"], "LEAK"
r0 = rows[0]
assert r0["n_out_total"] == 4 and r0["n_contracts_created"] == 1 and r0["n_calls_to_own_contracts_30d"] == 2
assert r0["n_failed_30d"] == 1 and r0["funded_by_mixer"] == 1 and r0["first_funder"] == TORN
assert abs(r0["account_age_days"] - 4.0) < 1e-3                      # exact first activity (mixer funding)
assert rows[1]["n_calls_to_own_contracts_30d"] == 1                  # 1h: the 30-min-before call excluded
print("4 leakage-free features at 0/1/6/24h: OK")

# 5. normal users: attackers excluded, history before their own anchor only
negs, pool = P.sample_negatives(ex, "mainnet", [VICT], a["anchor_block"], a["anchor_ts"], {ATT}, k=5, verbose=False)
assert negs and all(n["account"] != ATT for n in negs)
nr = P.account_rows(ex, "mainnet", 1, USER, negs[0]["anchor_block"], negs[0]["anchor_ts"], negs[0]["anchor_tx"], [VICT])
assert nr[0]["max_event_ts_used"] <= nr[0]["cutoff_ts"]
print("5 normal-user sampling: OK")

# 6. feature preparation: no cross-row statistics, leaky feature gone
D = pd.DataFrame([{**r0, "label": 1}, {**nr[0], "label": 0}])
E = P.prepare_features(D)
assert "gas_price_rel_incident" not in P.MODEL_FEATURES and "gas_price_gwei_mean_30d" not in P.MODEL_FEATURES
assert set(P.MODEL_FEATURES) <= set(E.columns)
E2 = P.prepare_features(D.iloc[[1]])                  # same row alone -> identical values
assert np.allclose(E.iloc[[1]][P.MODEL_FEATURES].fillna(-1).values, E2[P.MODEL_FEATURES].fillna(-1).values)
print("6 per-row feature preparation (no leakage): OK")

# 7. identity groups: same account across incidents, shared funder, funded-by-attacker
G = pd.DataFrame({
    "incident_id": ["I1", "I2", "I3", "I4", "I5", "I1", "I6", "I7"],
    "account":     [BOT,  BOT,  "0xa2", "0xa3", "0xa4", "0xn1", "0xa6", "0xa7"],
    "label":       [1, 1, 1, 1, 1, 0, 1, 1],
    "first_funder": ["", "", "0xf00d", "0xf00d", "0xa2", "", TORN, TORN]})
g, links = P.identity_groups(G)
gm = dict(zip(G.account, g))
assert gm["0xa2"] == gm["0xa3"] == gm["0xa4"]            # shared funder + funded by attacker
assert gm["0xa6"] != gm["0xa7"]                          # mixer funding does NOT link
assert gm["0xn1"] != gm[BOT]
assert g[G.account == BOT].nunique() == 1
print("7 identity groups: OK")
print("ALL TESTS PASSED")
