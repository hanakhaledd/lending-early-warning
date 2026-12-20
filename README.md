# Early Warning for DeFi Exploits

Code, data and results of the bachelor thesis *Early Warning for DeFi Exploits: Supervised Detection of Pre-Attack
Account Behaviour in Lending Protocols Using Cross-Protocol Holdout Evaluation* (Hana Khaled Maher Atef, German
International University, in cooperation with Ulm University).

The thesis asks whether supervised models can tell attacker accounts apart from normal users of DeFi lending protocols
using only what each account did before its transaction, and whether this works on lending protocols that the models
never saw during training. The dataset covers 52 lending exploits on 46 protocols and six blockchains, with 53 attacker
accounts and 317 normal users observed 0, 1, 6 and 24 hours before their transaction. Logistic Regression, Random Forest
and XGBoost are evaluated with leave-one-protocol-out evaluation.

**Dashboard:** https://lending-early-warning.streamlit.app/

## Repository map

| Folder or file | Contents |
|---|---|
| `notebooks/` | The eight Google Colab notebooks of the thesis, numbered in execution order. |
| `src/` | The Python modules that the notebooks write and import, copied unchanged (see `src/README.md`). |
| `dashboard/` | The published Streamlit dashboard (see `dashboard/README.md`). |
| `app_v4.py` | Launcher used by Streamlit Community Cloud; it runs `dashboard/app_v4.py`. |
| `data/` | The final dataset and the input packages for the notebooks (see `data/README.md`). |
| `results/` | The outputs of notebooks 02-06 as used in the thesis (see `results/README.md`). |
| `docs/` | `feature_dictionary.csv`, `feature_counts.csv` and `reproducibility_notes.md`. |
| `requirements.txt` | Pinned Python packages for the notebooks and the dashboard. |

## Notebooks in execution order

| No. | Notebook | Purpose | API key |
|---|---|---|---|
| 01 | [`01_dataset_build.ipynb`](https://github.com/hanakhaledd/lending-early-warning/blob/main/notebooks/01_dataset_build.ipynb) | Builds the labelled dataset: reads the DeFiHackLabs proof-of-concept files, selects and verifies the lending incidents, collects attacker and normal-user accounts and their histories, computes the 33 behavioural features at 0, 1, 6 and 24 hours, runs the leakage audit and builds the identity groups. | Yes |
| 02 | [`02_models_and_evaluation.ipynb`](https://github.com/hanakhaledd/lending-early-warning/blob/main/notebooks/02_models_and_evaluation.ipynb) | Exploratory analysis, feature preparation and the main experiments with Logistic Regression and Random Forest: leave-one-protocol-out evaluation, random split comparison (RQ1), observation horizons (RQ2), permutation importance and coefficients (RQ3) and the robustness checks. | No |
| 03 | [`03_xgboost_and_smote.ipynb`](https://github.com/hanakhaledd/lending-early-warning/blob/main/notebooks/03_xgboost_and_smote.ipynb) | Adds XGBoost and compares no weighting, class weighting, tuned weighting and SMOTE for all three models; repeats RQ1, RQ2 and RQ3 for XGBoost. | No |
| 04 | [`04_contract_code_features.ipynb`](https://github.com/hanakhaledd/lending-early-warning/blob/main/notebooks/04_contract_code_features.ipynb) | Finds the contracts each account deployed before its anchor transaction, builds the 13 contract-code features and compares three feature sets (32 behavioural, 45, 13 code only) for all three models at all four horizons (additional analysis for RQ3). | Yes |
| 05 | [`05_recover_selfdestructed_code.ipynb`](https://github.com/hanakhaledd/lending-early-warning/blob/main/notebooks/05_recover_selfdestructed_code.ipynb) | Recovers the code of the 29 self-destructed attacker contracts from their creation records, rebuilds the code features and repeats the contract-code comparison. | Yes |
| 06 | [`06_extra_checks.ipynb`](https://github.com/hanakhaledd/lending-early-warning/blob/main/notebooks/06_extra_checks.ipynb) | Repeats the class-imbalance comparison with all 45 features and runs the robustness checks for XGBoost. | No |
| 07 | [`07_build_dashboard.ipynb`](https://github.com/hanakhaledd/lending-early-warning/blob/main/notebooks/07_build_dashboard.ipynb) | Scores every account with leave-one-protocol-out models and SHAP explanations, trains the live-scanner models on all 370 accounts and builds the dashboard. | Optional |
| 08 | [`08_open_dashboard.ipynb`](https://github.com/hanakhaledd/lending-early-warning/blob/main/notebooks/08_open_dashboard.ipynb) | Opens the dashboard built by notebook 07 inside Google Colab. It is not needed to use the published dashboard. | Only for the live scanner |

Notebooks 02, 03 and 06 run from the prepared dataset in `data/` without any API key. Each notebook starts with a short
note giving its inputs, outputs and run time.

## Environment

The notebooks were run on Google Colab with Python 3.13.18, scikit-learn 1.6.1, XGBoost 3.4.1, imbalanced-learn 0.14.2,
pandas 2.2.3, NumPy 2.4.6 and Matplotlib 3.10.0. The dashboard runs on Streamlit Community Cloud with Python 3.12, Streamlit
1.67.0, SHAP 0.54.1 and the same scikit-learn and XGBoost versions (pandas 3.1.1 and NumPy 2.5.5 there; see `requirements.txt`). The random seed is 42 everywhere.

To run locally:

```
pip install -r requirements.txt
streamlit run app_v4.py          # the dashboard
```

## API keys

Data collection (notebook 01), the contract-code steps (04, 05) and the dashboard's live scanner need a free Etherscan
API key (https://etherscan.io/apis). Set it as the environment variable `ETHERSCAN_KEY` or type it when a notebook asks;
it is never written to a file. For the published dashboard the key is stored only in the Streamlit Cloud settings
(*Secrets*), as shown in `.streamlit/secrets.toml.example`. No key, token or password is stored in this repository.

## Reproducing the main results

Upload `data/final_dataset_package_corrected.zip` to notebook 02 and run all cells: it reproduces the
leave-one-protocol-out results of Chapter 4 (Tables 4.1 and 4.2, Figures 4.1 and 4.2) for Logistic Regression and
Random Forest; notebook 03 adds XGBoost. `docs/reproducibility_notes.md` maps every table and figure to its notebook and
result file.

## Data sources

DeFiHackLabs (https://github.com/SunWeb3Sec/DeFiHackLabs, commit `56adc62f`) and public blockchain data from the
Etherscan API V2, Blockscout and Routescan.
