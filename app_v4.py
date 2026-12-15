"""
Lending Early Warning v4 - Streamlit dashboard (thesis artefact).

Two views:
  * Thesis results: every account of the thesis scored with leave-one-protocol-out evaluation (45 features),
    with SHAP reasons (the v3 dashboard, same scores).
  * Live scanner: any wallet, on any of the six chains of the dataset, now or at a past moment. Its public history
    is downloaded and the same 45 features are built with the thesis code, then it is scored by the three models
    trained once on all 370 accounts (horizon 0).
Run with:  streamlit run app_v4.py      (the live scanner needs a free Etherscan API key)
"""
import datetime as dt
import os
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Lending Early Warning", page_icon=":material/shield:", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1400px;}
h1 {font-size: 1.9rem !important; font-weight: 650 !important; margin-bottom: 0 !important;}
h3 {font-size: 1.1rem !important; font-weight: 600 !important;}
[data-testid="stMetricValue"] {font-size: 1.7rem;}
[data-testid="stSidebar"] h2 {font-size: 0.8rem !important; text-transform: uppercase; letter-spacing: .06em;
                               color: #6b6b6b; margin-top: 1.2rem;}
.brand {font-size: 1.15rem; font-weight: 700; line-height: 1.2;}
.brand-sub {font-size: 0.82rem; color: #6b6b6b; margin-bottom: .4rem;}
.subtle {color: #6b6b6b; font-size: 0.9rem;}
</style>""", unsafe_allow_html=True)

MODELS = {"RF": "Random Forest", "LR": "Logistic Regression", "XGB": "XGBoost"}
UNITS = {"RF": "Change in attack probability", "LR": "Change in log-odds of attack", "XGB": "Change in log-odds of attack"}
CHAINS = {"mainnet": "Ethereum", "arbitrum": "Arbitrum", "polygon": "Polygon",
          "avalanche": "Avalanche", "mantle": "Mantle", "hyperevm": "HyperEVM"}
EXPLORERS = {"mainnet": "https://etherscan.io/address/", "arbitrum": "https://arbiscan.io/address/",
             "polygon": "https://polygonscan.com/address/", "avalanche": "https://snowtrace.io/address/",
             "mantle": "https://mantlescan.xyz/address/", "hyperevm": "https://hyperevmscan.io/address/"}
ATTACK, NORMAL = "#C2552B", "#2E6F95"
LABELS = {
    "account_age_days": "Account age (days)", "n_out_total": "Transactions ever sent",
    "n_out_30d": "Transactions sent, 30 days", "n_out_7d": "Transactions sent, 7 days",
    "n_out_24h": "Transactions sent, 24 hours", "n_out_1h": "Transactions sent, last hour",
    "n_in_30d": "Transactions received, 30 days", "n_internal_in_30d": "Value received from contracts, 30 days",
    "n_token_tx_30d": "Token transfers, 30 days", "n_distinct_tokens_30d": "Different tokens used, 30 days",
    "n_distinct_to_30d": "Different addresses sent to, 30 days", "iat_median_min_30d": "Typical minutes between transactions",
    "iat_min_min_30d": "Shortest gap between transactions (min)", "burstiness_30d": "Burstiness of timing",
    "gas_used_mean_30d": "Average gas per transaction", "gas_used_max_30d": "Largest gas in one transaction",
    "share_gas_over_1m_30d": "Share of transactions over 1M gas", "fail_ratio_30d": "Share of failed transactions",
    "n_failed_30d": "Failed transactions, 30 days", "n_contracts_created": "Contracts ever deployed",
    "n_contracts_created_30d": "Contracts deployed, 30 days", "creation_input_kb_max": "Largest deployed contract (KB)",
    "n_calls_to_own_contracts_30d": "Calls to own contracts, 30 days", "n_approvals_30d": "Token approvals, 30 days",
    "eth_in_30d": "Native coin received, 30 days", "eth_out_30d": "Native coin sent, 30 days",
    "funded_by_mixer": "Funded through Tornado Cash", "first_funding_is_internal": "First funds came from a contract",
    "hours_since_last_activity": "Hours since last activity", "has_created_contract": "Has deployed a contract",
    "hours_since_last_creation_f": "Hours since last deployment", "hours_since_first_funding_f": "Hours since first funding",
    "code_n_contracts": "Code: contracts with readable code", "code_kb_max": "Code: largest contract (KB)",
    "code_calls_max": "Code: most external calls in one contract", "code_has_flashloan": "Code: uses flash loans",
    "code_n_flash_max": "Code: flash-loan functions in one contract", "code_has_lending": "Code: calls lending functions",
    "code_n_lending_max": "Code: lending functions in one contract", "code_has_swap": "Code: swaps on an exchange",
    "code_has_oracle": "Code: reads prices or reserves", "code_n_categories_max": "Code: attack building blocks combined",
    "code_has_selfdestruct": "Code: can delete itself", "code_has_create": "Code: deploys further contracts",
    "code_selectors_max": "Code: distinct functions in one contract",
}
BINARY = {"funded_by_mixer", "first_funding_is_internal", "has_created_contract", "code_has_flashloan", "code_has_lending",
          "code_has_swap", "code_has_oracle", "code_has_selfdestruct", "code_has_create"}
NEVER = {"hours_since_last_creation_f", "hours_since_first_funding_f"}


@st.cache_data
def load(path=os.path.join(HERE, "data", "dashboard_scores_v3.csv")):
    df = pd.read_csv(path)
    df["short"] = df["account"].str[:6] + "…" + df["account"].str[-4:]
    df["chain_name"] = df["chain"].map(CHAINS).fillna(df["chain"])
    df["explorer"] = df["chain"].map(EXPLORERS).fillna("https://etherscan.io/address/") + df["account"]
    df["incident"] = pd.to_datetime(df["incident_date"].astype(str), errors="coerce").dt.strftime("%Y-%m-%d")
    df["status"] = np.where(df["pred"] == 1, "Alert", "No alert")
    df["outcome"] = np.select(
        [(df.pred == 1) & (df.label == 1), (df.pred == 1) & (df.label == 0), (df.pred == 0) & (df.label == 1)],
        ["Caught", "False alarm", "Missed"], default="Correctly cleared")
    df["truth"] = np.where(df["label"] == 1, "Attacker", "Normal user")
    return df


def fmt_value(f, v):
    if pd.isna(v):
        return "no data"
    if f in BINARY:
        return "yes" if v >= 0.5 else "no"
    if f in NEVER and v >= 99999:
        return "never"
    if f == "account_age_days" and v < 2:
        return f"{v * 24:.1f} h"
    return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:,.0f}"




def reasons_chart(contrib, model, n=8):
    """Horizontal bar chart of the largest SHAP contributions."""
    top = contrib.reindex(contrib.contribution.abs().sort_values(ascending=False).index).head(n).copy()
    top["direction"] = np.where(top.contribution > 0, "Towards attack", "Towards normal")
    top["bar"] = top.label + " = " + top.value
    h = 34 * len(top)
    chart = alt.Chart(top).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("contribution:Q", title=UNITS[model], axis=alt.Axis(grid=True, gridOpacity=0.4)),
        y=alt.Y("bar:N", sort=list(top.bar), title=None, scale=alt.Scale(paddingInner=0.3),
                axis=alt.Axis(labelLimit=320, labelOverlap=False, labelFontSize=12, ticks=False, domain=False)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Towards attack", "Towards normal"], range=[ATTACK, NORMAL]),
                        legend=None),
        tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("value:N", title="Value"),
                 alt.Tooltip("contribution:Q", title="Contribution", format="+.3f")],
    ).properties(height=h, padding={"left": 5, "right": 20, "top": 5, "bottom": 5}).configure_view(stroke=None)
    st.markdown(f'<p class="subtle"><span style="color:{ATTACK}">■</span> Towards attack &nbsp;&nbsp;'
                f'<span style="color:{NORMAL}">■</span> Towards normal use</p>', unsafe_allow_html=True)
    st.altair_chart(chart, width="stretch", height=h + 45)
    return top


def contrib_frame(feats, values, row):
    c = pd.DataFrame({"feature": feats, "contribution": values, "value": [fmt_value(f, row.get(f)) for f in feats]})
    c["label"] = c.feature.map(LABELS).fillna(c.feature)
    return c


def verdict(alert, score, thr, contrib):
    up = contrib[contrib.contribution > 0].nlargest(3, "contribution")
    down = contrib[contrib.contribution < 0].nsmallest(3, "contribution")
    if alert:
        st.error(f"**Alert** · score {score:.2f} is above the threshold of {thr:.2f}. Main reasons: "
                 + "; ".join(f"{x.label} = {x.value}" for x in up.itertuples()) + ".")
    else:
        st.success(f"**No alert** · score {score:.2f} is below the threshold of {thr:.2f}."
                   + (" Main signs of normal use: " + "; ".join(f"{x.label} = {x.value}" for x in down.itertuples()) + "."
                      if len(down) else ""))


try:
    data = load()
except FileNotFoundError:
    st.error("data/dashboard_scores_v3.csv was not found. Build the dashboard with 9_build_dashboard_v4.ipynb first.")
    st.stop()
FEATS = [c[2:] for c in data.columns if c.startswith("c_")]


# ================================================================ thesis results
def replay_page(model):
    st.sidebar.header("Filters")
    horizons = sorted(data.horizon_h.unique())
    h = st.sidebar.selectbox("Time before the attack", horizons,
                             format_func=lambda x: "0 h (at the anchor transaction)" if x == 0 else f"{x} h")
    view = data[(data.model == model) & (data.horizon_h == h)]
    proto = st.sidebar.selectbox("Protocol", ["All protocols"] + sorted(view.protocol.unique(), key=str.lower))
    chain = st.sidebar.selectbox("Chain", ["All chains"] + sorted(view.chain_name.unique()))
    alerts_only = st.sidebar.toggle("Alerts only", value=False)
    truth = st.sidebar.toggle("Show true labels", value=True,
                              help="A live system would not know the labels. They are shown to judge the alerts.")
    if proto != "All protocols":
        view = view[view.protocol == proto]
    if chain != "All chains":
        view = view[view.chain_name == chain]

    st.title("Thesis results")
    st.markdown(f'<p class="subtle">{MODELS[model]} · {h} h before the attack transaction · each account is scored by a '
                f'model that never saw its protocol (leave-one-protocol-out)</p>', unsafe_allow_html=True)

    n, att = len(view), int(view.label.sum())
    fl, tp = int(view.pred.sum()), int(((view.pred == 1) & (view.label == 1)).sum())
    fp = fl - tp
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accounts scored", n, help=f"{att} of them are verified attackers.", border=True)
    c2.metric("Alerts raised", fl, help=f"{fl / n:.0%} of the accounts in this view." if n else None, border=True)
    c3.metric("Attackers caught", f"{tp} / {att}", help=f"{tp / att:.0%} of the attackers are flagged." if att else None,
              border=True)
    c4.metric("False alarms", fp, help=f"{fp / fl:.0%} of the alerts." if fl else None, border=True)

    queue = view[view.pred == 1] if alerts_only else view
    queue = queue.sort_values("score", ascending=False).reset_index(drop=True)
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.subheader("Alert queue", help="Highest risk first. Select a row to see the account on the right.")
        if queue.empty:
            st.info("No accounts match these filters.")
            st.stop()
        cols = ["short", "protocol", "score"] + (["outcome"] if truth else ["status"]) + ["explorer"]
        table = queue[cols].rename(columns={"short": "Account", "protocol": "Protocol", "chain_name": "Chain",
                                            "score": "Risk score", "status": "Status", "outcome": "Outcome",
                                            "explorer": "Explorer"})
        config = {"Account": st.column_config.TextColumn("Account", width=105),
                  "Protocol": st.column_config.TextColumn("Protocol", width=115),
                  "Risk score": st.column_config.ProgressColumn("Risk score", min_value=0.0, max_value=1.0,
                                                                format="%.2f", width=100),
                  "Status": st.column_config.TextColumn("Status", width=80),
                  "Outcome": st.column_config.TextColumn("Outcome", width=100),
                  "Explorer": st.column_config.LinkColumn("Explorer", display_text="Open", width=65)}
        event = st.dataframe(table, column_config=config, hide_index=True, width="stretch", height=640,
                             on_select="rerun", selection_mode="single-row",
                             key=f"q-{model}-{h}-{proto}-{chain}-{alerts_only}-{truth}")
        st.markdown(f'<p class="subtle">{len(queue)} accounts</p>', unsafe_allow_html=True)
    pick = event.selection.rows[0] if event.selection.rows else 0
    r = queue.iloc[pick]

    with right:
        st.subheader("Account detail")
        with st.container(border=True):
            st.markdown(f"**`{r.short}`**")
            st.markdown(f'<p class="subtle">{r.protocol} · {r.chain_name} · incident on {r.incident}</p>',
                        unsafe_allow_html=True)
            a, b, c = st.columns(3)
            a.metric("Risk score", f"{r.score:.2f}")
            b.metric("Threshold", f"{r.threshold:.2f}",
                     help="Chosen on the training protocols of this fold, so it differs slightly between protocols.")
            c.metric("Outcome" if truth else "Status", r.outcome if truth else r.status)
            contrib = contrib_frame(FEATS, [r["c_" + f] for f in FEATS], r)
            verdict(r.pred == 1, r.score, r.threshold, contrib)
            st.link_button("Open in block explorer", r.explorer, width="stretch")

        st.subheader("Why this score", help=f"SHAP contributions from the {MODELS[model]} model that scored this account. "
                     "Features starting with 'Code:' describe the contracts the account deployed before the cutoff.")
        reasons_chart(contrib, model)

        st.subheader("All three models")
        same = data[(data.horizon_h == h) & (data.account == r.account) & (data.protocol == r.protocol)]
        same = same.assign(Model=same.model.map(MODELS)).sort_values("score", ascending=False)
        st.dataframe(same[["Model", "score", "threshold", "status"]].rename(
            columns={"score": "Risk score", "threshold": "Threshold", "status": "Status"}),
            column_config={"Risk score": st.column_config.NumberColumn(format="%.2f"),
                           "Threshold": st.column_config.NumberColumn(format="%.2f")},
            hide_index=True, width="stretch")


# ================================================================ live scanner
@st.cache_resource(show_spinner="Preparing the models (only the first time)…")
def frozen_models():
    import scanner as S
    return S.load_frozen(os.path.join(HERE, "models", "frozen_models.pkl"))


@st.cache_resource
def explorer(key):
    import history as P
    return P.Explorer(key, os.path.join(HERE, "api_cache_live"))


def api_key():
    try:
        k = st.secrets.get("ETHERSCAN_KEY", "")
    except Exception:
        k = ""
    k = k or os.environ.get("ETHERSCAN_KEY", "")
    if not k:
        st.sidebar.header("Data access")
        k = st.sidebar.text_input("Etherscan API key", type="password",
                                  help="A free key from etherscan.io. Kept in memory for this session only.")
    return k.strip()


@st.cache_data
def examples():
    ex = pd.read_csv(os.path.join(HERE, "data", "examples.csv"))
    ex["what"] = np.where(ex.label == 1, "Attacker", "Normal user")
    return ex


def load_example(ex):
    """Runs before the widgets are drawn, so it may change their values."""
    r = ex.iloc[st.session_state.get("example", 0)]
    t = dt.datetime.fromtimestamp(int(r.anchor_ts) - 1, dt.timezone.utc)
    st.session_state.update(addr=r.account, chain=r.chain, when="Past moment", day=t.date(),
                            clock=t.time().replace(microsecond=0))
    st.session_state.pop("result", None)


def live_page(model):
    import scanner as S
    key = api_key()
    st.title("Live scanner")
    st.markdown('<p class="subtle">Score any wallet from its public on-chain history, now or at a past moment, '
                'with the 45 thesis features and the three models.</p>', unsafe_allow_html=True)
    models, F, ref = frozen_models()

    now = dt.datetime.now(dt.timezone.utc)
    for k, v in {"addr": "", "chain": "mainnet", "when": "Now", "recover": True, "day": now.date(),
                 "clock": now.time().replace(second=0, microsecond=0)}.items():
        st.session_state.setdefault(k, v)

    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.text_input("Wallet address", key="addr", placeholder="0x…")
        c2.selectbox("Chain", list(CHAINS), format_func=CHAINS.get, key="chain")
        c3, c4, c5, c6 = st.columns([1.2, 1, 1, 1.3], vertical_alignment="bottom")
        c3.segmented_control("Scan the wallet as of", ["Now", "Past moment"], key="when")
        past = st.session_state.when == "Past moment"
        c4.date_input("Date (UTC)", key="day", disabled=not past)
        c5.time_input("Time (UTC)", key="clock", step=60, disabled=not past)
        c6.toggle("Recover self-destructed code", key="recover",
                  help="Contracts that deleted themselves are read from their creation record.")
        b1, b2, b3 = st.columns([1, 2.2, 0.9], vertical_alignment="bottom")
        go = b1.button("Scan wallet", type="primary", width="stretch")
        ex = examples()
        lab = [f"{r.what} · {r.protocol} · {CHAINS.get(r.chain, r.chain)} · {r.account[:8]}…" for r in ex.itertuples()]
        b2.selectbox("Example from the thesis data", range(len(ex)), format_func=lambda j: lab[j], key="example",
                     help="Loads the account and the moment one second before its lending transaction "
                          "(horizon 0 in the thesis). These accounts were part of the training data.")
        b3.button("Load example", width="stretch", on_click=load_example, args=(ex,))

    if go:
        addr, chain = st.session_state.addr.strip(), st.session_state.chain
        if not addr:
            st.warning("Enter a wallet address first, or choose an example and press **Load example**.")
            st.stop()
        if not key:
            st.error("Enter your Etherscan API key in the sidebar first.")
            st.stop()
        if past:
            ts = int(dt.datetime.combine(st.session_state.day, st.session_state.clock, dt.timezone.utc).timestamp())
        else:
            ts = int(time.time())
        if ts > time.time() + 60:
            st.error("The chosen moment is in the future.")
            st.stop()
        with st.status("Scanning the wallet…", expanded=True) as status:
            try:
                out = S.scan(explorer(key), models, F, chain, addr, ts, st.session_state.recover, say=st.write)
                status.update(label=f"Scan complete · {out['meta']['api_calls']} explorer calls · {out['meta']['seconds']} s",
                              state="complete", expanded=False)
                st.session_state["result"] = out
            except S.Rejected as e:
                status.update(label="This wallet cannot be scored", state="error", expanded=False)
                st.warning(str(e))
                st.session_state.pop("result", None)
            except Exception as e:
                status.update(label="The block explorer could not be reached", state="error", expanded=False)
                st.error(f"{type(e).__name__}: {str(e)[:300]}")
                st.session_state.pop("result", None)

    out = st.session_state.get("result")
    if out:
        show_result(out, model, models, F, ref)


def show_result(out, model, models, F, ref):
    m, row, res = out["meta"], out["row"], out["scores"]
    r = res[model]
    when = dt.datetime.fromtimestamp(m["as_of_ts"], dt.timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    short = m["address"][:6] + "…" + m["address"][-4:]

    st.subheader(f"Result for {short} on {CHAINS[m['chain']]}")
    st.markdown(f'<p class="subtle">History up to {when} (block {m["block"]:,}) · {MODELS[model]}</p>',
                unsafe_allow_html=True)
    age = row["account_age_days"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Risk score", f"{r['score']:.2f}", border=True)
    c2.metric("Threshold", f"{r['threshold']:.2f}", border=True)
    c3.metric("Status", "Alert" if r["alert"] else "No alert", border=True)
    c4.metric("Account age", fmt_value("account_age_days", age) + ("" if pd.isna(age) or age < 2 else " days"), border=True)
    c5.metric("Contracts deployed", int(row["n_contracts_created"]), border=True)
    contrib = contrib_frame(F, r["contrib"], row)
    verdict(r["alert"], r["score"], r["threshold"], contrib)

    t1, t2, t3, t4 = st.tabs(["Explanation", "Comparison with thesis data", "Deployed contracts", "Scan details"])
    with t1:
        left, right = st.columns([1.5, 1], gap="large")
        with left:
            st.markdown("**Why this score**")
            top = reasons_chart(contrib, model)
        with right:
            st.markdown("**All three models**")
            st.dataframe(pd.DataFrame([{"Model": MODELS[k], "Risk score": v["score"], "Threshold": v["threshold"],
                                        "Status": "Alert" if v["alert"] else "No alert"} for k, v in res.items()]),
                         column_config={"Risk score": st.column_config.NumberColumn(format="%.2f"),
                                        "Threshold": st.column_config.NumberColumn(format="%.2f")},
                         hide_index=True, width="stretch")
            st.link_button("Open in block explorer", EXPLORERS[m["chain"]] + m["address"], width="stretch")
    with t2:
        feats = list(top.feature)
        comp = pd.DataFrame({"Feature": [LABELS.get(f, f) for f in feats],
                             "This wallet": [fmt_value(f, row.get(f)) for f in feats],
                             "Attackers (median)": [fmt_value(f, ref["attackers"][f].median()) for f in feats],
                             "Normal users (median)": [fmt_value(f, ref["normal"][f].median()) for f in feats]})
        st.dataframe(comp, hide_index=True, width="stretch")
        st.markdown('<p class="subtle">The eight features that influence this score most. Medians of the 53 attackers and '
                    '317 normal users, just before their transaction to the lending protocol.</p>', unsafe_allow_html=True)
    with t3:
        cs = [c for c in out["contracts"] if c["created_ts"] <= m["as_of_ts"]]
        if not cs:
            st.info("This wallet had not deployed any contract by this moment.")
        else:
            yn = lambda s, k: ("Yes" if s[k] > 0 else "No") if s else "–"
            tab = pd.DataFrame([{
                "Contract": EXPLORERS[m["chain"]] + c["contract"],
                "Created (UTC)": dt.datetime.fromtimestamp(c["created_ts"], dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "Deployed": "Directly" if c["via"] == "direct" else "Via factory",
                "Code": c["code_source"].split(" (")[0].capitalize(),
                "Flash loan": yn(c["signals"], "n_flash"), "Lending": yn(c["signals"], "n_lending"),
                "Swap": yn(c["signals"], "n_swap"), "Self-destruct": yn(c["signals"], "has_selfdestruct"),
                "Size (KB)": round(c["signals"]["kb"], 1) if c["signals"] else None} for c in cs])
            st.dataframe(tab.sort_values("Created (UTC)", ascending=False), hide_index=True, width="stretch",
                         column_config={"Contract": st.column_config.LinkColumn(
                             "Contract", display_text=r"https://.*/address/(0x.{8})")})
    with t4:
        st.markdown(
            f"- **Moment:** {when}, block {m['block']:,}. Only events up to this moment are used.\n"
            f"- **History read:** {m['n_tx']:,} transactions, {m['n_internal']:,} internal transfers, {m['n_token']:,} token "
            f"transfers" + (" (longer than 10,000 rows, so cut as in the dataset)" if m["truncated"] else "") + ".\n"
            f"- **Contracts:** {m['factory_tx_checked']} large transactions checked for factory deployments; "
            f"{m['lost_code']} self-destructed, {m['recovered_code']} recovered.\n"
            f"- **Source:** {m['source'].capitalize()}, {m['api_calls']} calls in {m['seconds']} s.\n"
            "- **Models:** trained once on all 370 thesis accounts (53 attackers, 317 normal users) with the thesis "
            "procedure. Their performance on unseen protocols is measured in the thesis, not here.\n"
            "- **Reading the score:** it shows how much the wallet's history resembles the attackers' pre-attack history. "
            "Attackers are far rarer among real wallets than in the thesis data (14%), so the score is for ranking "
            "wallets for review, not proof of an attack.")


# ================================================================ navigation
st.sidebar.markdown('<div class="brand">Lending Early Warning</div>'
                    '<div class="brand-sub">Pre-attack detection for DeFi lending</div>', unsafe_allow_html=True)
st.sidebar.header("View")
page = st.sidebar.radio("View", ["Thesis results", "Live scanner"], label_visibility="collapsed")
st.sidebar.header("Model")
model = st.sidebar.selectbox("Model", list(MODELS), format_func=MODELS.get, label_visibility="collapsed")
if page == "Thesis results":
    replay_page(model)
else:
    live_page(model)
