# Reproducibility notes

## Environment

| Item | Value |
|---|---|
| Notebooks | Google Colab, Python 3.13.18 (standard CPU runtime) |
| Dashboard | Streamlit Community Cloud, Python 3.12 (also tested locally with Python 3.12.3) |
| Notebook packages | scikit-learn 1.6.1, XGBoost 3.4.1, imbalanced-learn 0.14.2, pandas 2.2.3, NumPy 2.4.6, Matplotlib 3.10.0 |
| Dashboard packages | Streamlit 1.67.0, SHAP 0.54.1, scikit-learn 1.6.1, XGBoost 3.4.1, pandas 3.1.1, NumPy 2.5.5 (`requirements.txt`) |
| Random seed | 42 for sampling normal users, model training (`random_state`), cross-validation splits, SMOTE, permutation importance and bootstrap resampling |

## Execution order and intermediate files

| Step | Notebook | Needs | Produces |
|---|---|---|---|
| 1 | `01_dataset_build` | Etherscan key, internet | `final_dataset_package_corrected.zip` |
| 2 | `02_models_and_evaluation` | `final_dataset_package_corrected.zip` | `implementation_results.zip` |
| 3 | `03_xgboost_and_smote` | `final_dataset_package_corrected.zip` | `implementation_v2_results.zip` |
| 4 | `04_contract_code_features` | `final_dataset_package_corrected.zip`, Etherscan key | `contract_code_results.zip` |
| 5 | `05_recover_selfdestructed_code` | both zips above, Etherscan key | `selfdestruct_results.zip` |
| 6 | `06_extra_checks` | `final_dataset_package_corrected.zip`, `contract_code_results.zip` | `extra_checks_results.zip` |
| 7 | `07_build_dashboard` | `final_dataset_package_corrected.zip`, `contract_code_results.zip` | `dashboard_v4_artefact.zip` |
| 8 | `08_open_dashboard` | `dashboard_v4_artefact.zip` | a running local copy of the dashboard |

Both input zips are in `data/`, so notebooks 02-07 can be run without repeating data collection. Notebooks 02, 03 and 06
need no API key.

## Where each thesis result comes from

| Thesis | Notebook | File |
|---|---|---|
| Table 3.1 (class distribution) | 02 | `results/02_models_and_evaluation/A1_class_distribution.csv` |
| Table 3.3 and Figure 3.2 (attackers and normal users) | 02, 04 | `results/02_models_and_evaluation/A2_descriptive_by_class_h0.csv`, `A2_behaviour_shares.csv`; `results/04_contract_code/code_features_by_class_h0.csv` |
| Table 4.1 (RQ1) | 02, 03 | `results/02_models_and_evaluation/D_rq1_random_vs_lopo.csv`, `D_per_protocol_h0.csv`; `results/03_xgboost_and_smote/B_xgb_random_vs_lopo.csv` |
| Table 4.2 and Figure 4.1 (RQ2) | 02, 03 | `results/02_models_and_evaluation/E_rq2_horizons.csv`; `results/03_xgboost_and_smote/C_xgb_horizons.csv` |
| Figure 4.2 (RQ3, feature groups) | 02, 03 | `results/02_models_and_evaluation/F_permutation_importance_groups.csv`, `F_permutation_importance_features.csv`, `F_lr_coefficients.csv`; `results/03_xgboost_and_smote/D_xgb_group_importance.csv` |
| Table 4.3 (class weighting and SMOTE, 32 features) | 03 | `results/03_xgboost_and_smote/A_models_and_imbalance_h0.csv`, `A2_paired_differences.csv` |
| Table 4.4 (contract-code features, additional analysis for RQ3) | 04 | `results/04_contract_code/results_all.csv`, `paired_differences.csv`, `group_importance_setupB_h0.csv` |
| Table 4.5 (class weighting and SMOTE, 45 features) | 06 | `results/06_extra_checks/A_imbalance_45_features_h0.csv`, `A2_paired_differences_45_features.csv` |
| Section 4.4.3 (recovered self-destructed code) | 05 | `results/05_recover_selfdestructed_code/results_recovered.csv`, `paired_differences_recovered.csv` |
| Table 4.6 (robustness) | 02, 06 | `results/02_models_and_evaluation/G_robustness.csv`; `results/06_extra_checks/B_robustness_xgboost.csv` |
| Figures 4.3 and 4.4 (dashboard) | 07 | `dashboard/data/dashboard_scores_v3.csv`, `dashboard/models/frozen_models.pkl` |

Notebooks 05, 06 and 07 first check that they reproduce the earlier results exactly before adding anything new.

## Known limitations

* **Data collection is not fully repeatable.** Notebook 01 depends on free explorer services, which can fail, change
  rate limits or stop covering a chain; five incidents were lost to such failures in the thesis run. The prepared dataset
  in `data/` is therefore the reference for all later notebooks.
* **Model results are deterministic** for a given dataset and package versions (fixed seed 42, CPU training); different
  package versions may change the last decimal places.
* **The live scanner** downloads current data from the explorers, so its output depends on what the services return at
  that moment. Its scores on new wallets have not been evaluated and should not be read as validated predictions or as
  continuous monitoring.
