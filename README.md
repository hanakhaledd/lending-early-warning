# Lending Early Warning

Dashboard for the bachelor thesis *Early Warning for DeFi Exploits: Supervised Detection of Pre-Attack Account
Behaviour in Lending Protocols Using Cross-Protocol Holdout Evaluation* (Hana Khaled Maher Atef, German International
University).

**Open the dashboard:** [https://your-app-name.streamlit.app](https://lending-early-warning.streamlit.app/)

## What it shows
- **Thesis results** – every account of the thesis results, scored by a model that never saw its lending protocol
  (leave-one-protocol-out evaluation, 45 features) at 0, 1, 6 and 24 hours before its transaction, with an alert queue,
  the outcome of every alert and the reasons behind every score.
- **Live scanner** – any wallet on Ethereum, Arbitrum, Polygon, Avalanche, Mantle or HyperEVM, now or at a past moment.
  Its public history is downloaded, the 45 features are built, and Logistic Regression, Random Forest and XGBoost
  score it and explain the score.

The score ranks wallets for review; it is not proof of an attack.

## Run it on your computer
    pip install -r requirements.txt
    streamlit run app_v4.py

The live scanner needs a free Etherscan API key (https://etherscan.io/apis). Type it in the sidebar, or put it in
`.streamlit/secrets.toml` (see `secrets.toml.example`). Never commit your key.

## Files
| File | What it is |
|---|---|
| `app_v4.py` | the Streamlit app |
| `scanner.py` | live scanner: features, scores and explanations for one wallet |
| `history.py` | downloads a wallet's history and builds the 32 behavioural features |
| `contract_code.py` | reads the contracts a wallet deployed and builds the 13 code features |
| `code_recovery.py` | recovers the code of contracts that deleted themselves |
| `models/frozen_models.pkl` | the three trained models |
| `model_parts.py` | log(1 + x) step used by the saved Logistic Regression model |
| `data/dashboard_scores_v3.csv` | scores and explanations shown in the Thesis results view |
| `data/examples.csv` | example wallets for the live scanner |
