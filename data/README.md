# Data

All data were built from free public sources: the DeFiHackLabs repository (fixed at commit `56adc62f`) and public
blockchain data from the Etherscan API V2, with Blockscout and Routescan as fallbacks. The files contain public
blockchain addresses and features computed from public transaction histories; no private or personal data are included.
The raw explorer downloads (API caches) are not included, because they are large and can be rebuilt with notebook 01.

| File | Rows | Description |
|---|---|---|
| `final_dataset.csv` | 1,360 | Main dataset: one row per account and observation horizon (0, 1, 6 and 24 hours), with identifiers, the label, the 33 behavioural features and audit columns. |
| `final_dataset_h0.csv` | 370 | The same at horizon 0 only (53 attackers, 317 normal users). |
| `dataset_with_code_features.csv` | 1,360 | `final_dataset.csv` plus the 13 contract-code features (expanded 45-feature analysis). |
| `feature_list.json` | | The 32 primary behavioural features, the sensitivity feature and the grouping columns used by the models. |
| `identity_links.csv` | | The 7 links between accounts that are probably the same person (identity groups). |
| `fold_plan.csv` | | Accounts per protocol for leave-one-protocol-out evaluation. |
| `incident_status.csv` | | Every candidate lending incident and why it was kept or removed. |
| `robustness_excluded_attacker_rows.csv` | | Excluded attacker rows (front-runners, rescues, multi-step attacks), used only in a robustness check. |
| `corrections_summary.json` | | Summary of the final corrections. |
| `final_dataset_package_corrected.zip` | | The dataset package exactly as produced by notebook 01; upload it when notebooks 02-07 ask for it. |
| `contract_code_results.zip` | | The output of notebook 04; upload it when notebooks 05-07 ask for it. |

The meaning of every feature is given in `docs/feature_dictionary.csv`. Columns such as `incident_id`, `protocol`,
`chain`, `account` and dates are identifiers and are never used as model inputs.
