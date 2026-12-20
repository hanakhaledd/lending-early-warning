# Dashboard

The early-warning dashboard of Section 4.5 of the thesis, published at https://lending-early-warning.streamlit.app/.
Streamlit Community Cloud starts it through `app_v4.py` in the repository root, which runs `dashboard/app_v4.py`.

| File | What it does |
|---|---|
| `app_v4.py` | The Streamlit app with two views: **Thesis results** and **Live scanner**. |
| `scanner.py` | Live scanner: downloads a wallet's history, builds the same 45 features and scores them with the three models. |
| `history.py` | Explorer access and the 33 behavioural features (the dataset pipeline, trimmed to what the scanner needs). |
| `contract_code.py` | Finds deployed contracts and builds the 13 contract-code features. |
| `code_recovery.py` | Recovers the code of self-destructed contracts. |
| `model_parts.py` | The log(1 + x) step of the Logistic Regression pipeline, needed to load the saved models. |
| `models/frozen_models.pkl` | Logistic Regression, Random Forest and XGBoost trained once on all 370 accounts (45 features) for the live scanner. |
| `data/dashboard_scores_v3.csv` | Leave-one-protocol-out scores and SHAP explanations of every account, all models and horizons (Thesis results view). |
| `data/examples.csv` | Example wallets offered in the live scanner. |

These files come from `dashboard_v4_artefact.zip`, built by `notebooks/07_build_dashboard.ipynb`. For deployment the
modules were trimmed to what the app needs and the models were saved without notebook-specific code, so that they load
on the Python version of Streamlit Community Cloud; the scores and the models are unchanged.

**Thesis results** works without any key. **Live scanner** needs a free Etherscan API key, stored only in the Streamlit
Cloud settings (*App settings > Secrets*) as `ETHERSCAN_KEY = "..."`; see `.streamlit/secrets.toml.example`. Never commit a
file called `secrets.toml`.

Run locally: `pip install -r requirements.txt`, then `streamlit run app_v4.py` from the repository root.
