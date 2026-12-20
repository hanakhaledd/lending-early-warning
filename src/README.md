# Source modules

The notebooks write these modules with `%%writefile` and then import them. The copies here are identical to the
code in the notebooks, so they can be read or reused without opening a notebook.

| Folder | Module | Used by notebook | What it does |
|---|---|---|---|
| `data_collection/` | `parse_defihacklabs.py` | 01 | Reads the DeFiHackLabs proof-of-concept files (date, chain, fork block, attack transactions, addresses). |
| `data_collection/` | `curate_lending.py` | 01 | The hand-checked list of lending incidents and their protocols. |
| `data_collection/` | `pipeline.py` | 01, 07 | Explorer access with fallbacks, attack verification, account sampling and the 33 behavioural features. |
| `preprocessing/` | `postprocess_corrections.py` | 01 | Final corrections of the dataset (multi-step attacks, rescue, identity links). |
| `feature_engineering/` | `code_tools.py` | 04, 05, 07 | Finds deployed contracts and turns their bytecode into the 13 contract-code features. |
| `feature_engineering/` | `recover_code.py` | 05, 07 | Recovers the code of self-destructed contracts from their creation records. |
| `modelling/` | `thesis_models.py` | 02 | Logistic Regression and Random Forest pipelines, leave-one-protocol-out evaluation, metrics, bootstrap intervals, permutation importance. |
| `modelling/` | `thesis_models_v2.py` | 03, 06 | `thesis_models.py` plus XGBoost and SMOTE. |
| `modelling/` | `thesis_models3.py` | 04, 05, 07 | The same models and evaluation for the contract-code analyses and the dashboard. |
| `data_collection/` | `test_final.py` | 01 | Offline tests of the data pipeline on a simulated blockchain, run before any real data are collected. |

There is no separate evaluation folder: the evaluation functions (leave-one-protocol-out, PR-AUC and the other metrics,
bootstrap confidence intervals, per-protocol results and permutation importance) are part of the modelling modules,
because every notebook uses them together with the models.
