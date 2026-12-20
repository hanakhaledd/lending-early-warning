# Source: written by notebook 01 (%%writefile postprocess_corrections.py); copied here unchanged.
"""
postprocess_corrections.py - final corrections applied to final_dataset_package.zip after the Colab run.
Usage:  python postprocess_corrections.py <unzipped package folder> <output folder>

Corrections (all decided after inspecting the real run; documented in the suitability report):
 C1  Attack-step leakage: attackers that called the victim contracts BEFORE the documented attack tx.
     The PoC lists one example tx of a multi-transaction attack, so earlier attack steps fell inside the
     'pre-attack' window. Affected incidents are moved out of the primary dataset.
 C2  Suspected rescuer, not attacker: ParaSpace (2023-03). BlockSec intercepted the attack and reused the
     exploit to rescue the funds; the documented tx sender is a 315-day-old, 117-tx account. Moved out.
 C3  Identity groups recomputed: 'attackers of the same incident' now links ORIGINAL attackers only
     (a front-runner and the original attacker are different people).
 C4  Incident status reasons corrected (free fallback rate-limited while downloading wallet histories).
 C5  Primary feature set excludes n_calls_to_victim_before (its class difference is partly created by the
     sampling design: normal users are drawn from protocol users). It stays in the file as a
     sensitivity feature.
"""
import sys, os, json, zipfile
import numpy as np, pandas as pd

IN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
F = pd.read_csv(f"{IN}/final_dataset.csv")
R = pd.read_csv(f"{IN}/robustness_frontrunner_rows.csv")
S = pd.read_csv(f"{IN}/incident_status.csv")
FL = json.load(open(f"{IN}/feature_list.json"))
FD = pd.read_csv(f"{IN}/feature_dictionary.csv")
HORIZONS = sorted(F.horizon_h.unique()); MIN_NORMAL = 5
MIXERS = {"0x12d66f87a04a9e220743712ce6d9bb1b5616b8fc", "0x47ce0c6ed5b0ce3d3a51fdb1c52dc66a7c3c2936",
          "0x910cbd523d972eb0a6f4cae4618ad62622b39dbf", "0xa160cdab225685da1d56aa342ad8841c3b53f291",
          "0xd90e2f925da726b50c4ed8d0fb90ad053324f31b", "0x84443cfd09a48af6ef360c6976c5392ac5023a1f",
          "0xd47438c816c9e7f2e2888e060936a499af9582b3", "0x330bdfade01ee9bf63c209ee33102dd334618e0a",
          "0x1e34a77868e19a6647b1f2f47b51ed72dede95dd"}
before = {"incidents": F.incident_id.nunique(), "protocols": F.protocol.nunique(),
          "attackers_h0": int(((F.horizon_h == 0) & (F.label == 1)).sum()),
          "normal_h0": int(((F.horizon_h == 0) & (F.label == 0)).sum())}

# ---- C1: attackers that called the victim before the documented attack tx ----
h0 = F[F.horizon_h == 0]
c1 = sorted(h0[(h0.label == 1) & (h0.n_calls_to_victim_before > 0)].incident_id.unique())
# ---- C2: suspected rescuer (security firm front-ran the attacker) ----
c2 = ["20230317_ParaSpaceNFT"]
reason = {i: "attacker called the victim before the documented attack tx (PoC lists one example tx of a "
             "multi-tx attack): earlier attack steps would leak into features" for i in c1}
reason.update({i: "documented tx sender is likely BlockSec's rescue (it intercepted the attack and reused the "
                  "exploit); original attacker not identified" for i in c2})
moved = F[F.incident_id.isin(reason) & (F.label == 1)].copy()
moved["role"] = moved.incident_id.map({**{i: "attack_step_before_anchor" for i in c1},
                                        **{i: "suspected_rescuer" for i in c2}})
D = F[~F.incident_id.isin(reason)].copy()
R2 = pd.concat([R, moved[[c for c in R.columns if c in moved.columns]]], ignore_index=True)
R2["exclusion_reason"] = R2.role.map({"frontrunner_or_whitehat": "MEV front-runner / whitehat (c0ffeebabe.eth)",
                                      "attack_step_before_anchor": "earlier attack step before the documented tx",
                                      "suspected_rescuer": "suspected rescuer (BlockSec), not the attacker"})

# ---- C3: identity groups (original attackers only for the same-incident rule) ----
def identity_groups(rows):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b): parent[find(a)] = find(b)
    links = []
    for a in rows.account.unique(): find(a)
    att = rows[(rows.label == 1) & (rows.role == "original")]
    for inc, g in att.groupby("incident_id"):
        accs = list(g.account.unique())
        for b in accs[1:]: union(accs[0], b); links.append((accs[0], b, f"original attackers of the same incident {inc}"))
    ff = att[att.first_funder.fillna("") != ""].groupby("account").first_funder.first()
    for acc, fu in ff.items():
        if fu in set(att.account) and fu != acc: union(acc, fu); links.append((acc, fu, "first funded by another attacker"))
    ffm = ff[~ff.isin(MIXERS)]
    for fu, accs in ffm.groupby(ffm):
        accs = list(accs.index)
        if len(accs) > 1 and att[att.account.isin(accs)].incident_id.nunique() > 1:
            for b in accs[1:]: union(accs[0], b); links.append((accs[0], b, f"same first funder {fu} (often an exchange; linked conservatively)"))
    multi = rows.groupby("account").incident_id.nunique()
    for acc in multi[multi > 1].index:
        links.append((acc, acc, f"same account in {multi[acc]} incidents"))
    roots = {a: find(a) for a in rows.account.unique()}
    ids = {r: f"G{i:04d}" for i, r in enumerate(sorted(set(roots.values())))}
    return rows.account.map(lambda a: ids[roots[a]]), pd.DataFrame(links, columns=["account", "linked_to", "reason"]).drop_duplicates()
D["identity_group"], LINKS = identity_groups(D)
R2["identity_group"] = R2.account.map(dict(zip(D.account, D.identity_group))).fillna("R-" + R2.account.str[:10])

# ---- C5: primary feature set ----
PRIMARY = [f for f in FL["model_features"] if f != "n_calls_to_victim_before"]
SENSITIVITY = ["n_calls_to_victim_before"]
FD["in_primary_model"] = np.where(FD.feature.isin(PRIMARY), "yes", "no (sensitivity check only)")
FD.loc[FD.feature == "n_calls_to_victim_before", "note"] = ("Excluded from the primary model: normal users are sampled from protocol users, "
    "so this difference is partly created by the sampling design. Used only in a sensitivity check.")

# ---- recompute flags, eligibility, common set ----
D["review_called_victim_before"] = 0
fold = []
for h in HORIZONS:
    g = D[D.horizon_h == h].groupby("protocol").label.agg(attackers="sum", total="size")
    g["normal"] = g.total - g.attackers
    for p, r in g.iterrows():
        fold.append({"horizon_h": h, "protocol": p, "attackers": int(r.attackers), "normal": int(r.normal),
                     "both_classes": bool(r.attackers > 0 and r.normal > 0),
                     "per_protocol_metrics": bool(r.attackers > 0 and r.normal >= MIN_NORMAL)})
FOLDS = pd.DataFrame(fold)
el = FOLDS.set_index(["horizon_h", "protocol"]).per_protocol_metrics
D["eligible_per_protocol_test"] = [int(el[(h, p)]) for h, p in zip(D.horizon_h, D.protocol)]
cnt = D.groupby(["incident_id", "account", "label"]).horizon_h.nunique()
keys = set(cnt[cnt == len(HORIZONS)].index)
D["in_common_set"] = [int(k in keys) for k in zip(D.incident_id, D.account, D.label)]

# ---- C4: incident status ----
rl = "the free fallback service for this chain was rate-limited / unavailable while downloading wallet histories"
S.loc[S.reason.eq("attacker wallet had no observable history or an API error"), "reason"] = rl
for i, why in reason.items():
    S.loc[S.incident_id == i, ["status", "reason"]] = ["excluded", why]
S.loc[S.incident_id.isin(D.incident_id), ["status", "reason"]] = ["included", ""]

# ---- checks ----
obs = D
assert (obs.max_event_ts_used <= obs.cutoff_ts).all() and (obs.cutoff_ts < obs.anchor_ts).all()
assert not (set(D[D.label == 1].account) & set(D[D.label == 0].account))
assert D[D.label == 0].groupby("account").protocol.nunique().max() == 1
assert not D.duplicated(["incident_id", "account", "label", "horizon_h"]).any()
assert (D[D.label == 1].role == "original").all()
assert set(D[D.label == 1].incident_id) == set(D.incident_id)
grp_span = D.groupby("identity_group").protocol.nunique()

# ---- save ----
D.to_csv(f"{OUT}/final_dataset.csv", index=False)
D[D.horizon_h == 0].to_csv(f"{OUT}/final_dataset_h0.csv", index=False)
json.dump({"primary_model_features": PRIMARY, "sensitivity_features": SENSITIVITY, "label": "label",
           "holdout_group": "protocol", "identity_group": "identity_group", "horizon": "horizon_h",
           "robustness_flags": ["confidence", "attack_tx_source", "review_established_account"]},
          open(f"{OUT}/feature_list.json", "w"), indent=1)
FD.to_csv(f"{OUT}/feature_dictionary.csv", index=False)
FOLDS.to_csv(f"{OUT}/fold_plan.csv", index=False)
S.to_csv(f"{OUT}/incident_status.csv", index=False)
R2.to_csv(f"{OUT}/robustness_excluded_attacker_rows.csv", index=False)
LINKS.to_csv(f"{OUT}/identity_links.csv", index=False)

after = {"incidents": D.incident_id.nunique(), "protocols": D.protocol.nunique(),
         "attackers_h0": int(((D.horizon_h == 0) & (D.label == 1)).sum()),
         "normal_h0": int(((D.horizon_h == 0) & (D.label == 0)).sum())}
summary = {"before": before, "after": after, "c1_incidents": c1, "c2_incidents": c2,
           "identity_groups_spanning_protocols": int((grp_span > 1).sum()), "links": len(LINKS)}
json.dump(summary, open(f"{OUT}/corrections_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
