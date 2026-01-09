import streamlit as st
import pandas as pd
import requests

# Change this if your Flask runs on another host/port
BACKEND_BASE_URL = "http://localhost:5000"

st.set_page_config(page_title="Investing Assistant", layout="wide")

st.title("🤖 Investing Assistant Dashboard")

st.markdown(
    """
This app uses:

- **Flask backend** (KiteConnect + yfinance + Gemini)
- **Streamlit frontend** (this UI)

Make sure your Flask server is running at `http://localhost:5000`
and you have logged in with Zerodha (for portfolio features).
"""
)

# ---------- Session state setup ----------
if "portfolio_loaded" not in st.session_state:
    st.session_state.portfolio_loaded = False
if "portfolio_summary" not in st.session_state:
    st.session_state.portfolio_summary = None
if "portfolio_holdings" not in st.session_state:
    st.session_state.portfolio_holdings = None
if "portfolio_issues" not in st.session_state:
    st.session_state.portfolio_issues = None
if "profile_data" not in st.session_state:
    st.session_state.profile_data = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": "user"/"assistant", "content": "..."}

tab1, tab2, tab3 = st.tabs([
    "📊 Smart Portfolio Analyzer",
    "🔍 Beginner Stock Checker",
    "💬 Stock Chatbot",
])

# ----------------- TAB 1: SMART PORTFOLIO ANALYZER -----------------
with tab1:
    st.header("📊 Smart Portfolio Analyzer (from Zerodha Holdings)")
    st.write(
        "This analyzes your live **Kite holdings** and gives a beginner-friendly risk overview.\n\n"
        "First, open the Flask backend in your browser and login with Zerodha:\n"
        "`http://localhost:5000/` → `Login with Zerodha`."
    )

    # --------- STEP 1: If portfolio not loaded yet, show only 'Analyze' button ---------
    if not st.session_state.portfolio_loaded:
        if st.button("Analyze My Zerodha Portfolio"):
            with st.spinner("Contacting backend and analyzing portfolio..."):
                try:
                    resp = requests.get(f"{BACKEND_BASE_URL}/api/smart-portfolio", timeout=20)
                except Exception as e:
                    st.error(f"Could not connect to backend: {e}")
                else:
                    if resp.status_code == 401:
                        st.error(
                            "You are not logged in. Go to the Flask app, click 'Login with Zerodha', "
                            "complete login, then try again."
                        )
                    elif not resp.ok:
                        st.error(f"Backend error: {resp.text}")
                    else:
                        data = resp.json()
                        if "error" in data:
                            st.error(f"Backend error: {data['error']}")
                        else:
                            # Load profile once
                            profile_data = None
                            try:
                                prof_resp = requests.get(f"{BACKEND_BASE_URL}/api/profile", timeout=10)
                                if prof_resp.ok:
                                    profile_data = prof_resp.json()
                            except Exception as e:
                                st.warning(f"Could not load profile details: {e}")

                            # Save everything in session_state
                            st.session_state.profile_data = profile_data
                            st.session_state.portfolio_summary = data["summary"]
                            st.session_state.portfolio_holdings = pd.DataFrame(data["holdings"])
                            st.session_state.portfolio_issues = data["issues"]
                            st.session_state.portfolio_loaded = True

                            st.rerun()

    # --------- STEP 2: If portfolio is loaded, show summary, charts & AI button ---------
    if st.session_state.portfolio_loaded:
        summary = st.session_state.portfolio_summary
        holdings = st.session_state.portfolio_holdings.copy()
        issues = st.session_state.portfolio_issues
        profile_data = st.session_state.profile_data

        # Profile section
        if profile_data:
            st.subheader("👤 Stockholder (Kite Profile)")
            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("Client ID", profile_data.get("user_id", "N/A"))
            pc2.metric("Name", profile_data.get("user_name", "N/A"))
            pc3.metric("User Type", profile_data.get("user_type", "N/A"))

            st.write(
                f"**Email:** {profile_data.get('email', 'N/A')}  \n"
                f"**Broker:** {profile_data.get('broker', 'N/A')}"
            )

            st.caption(
                "Exchanges: " + ", ".join(profile_data.get("exchanges", [])) +
                " | Products: " + ", ".join(profile_data.get("products", []))
            )

        if holdings.empty:
            st.warning("No holdings found in your Zerodha account.")
        else:
            # Add return %
            holdings["return_pct"] = holdings.apply(
                lambda row: (row["pnl"] / row["invested_value"] * 100)
                if row["invested_value"] not in (0, None)
                else 0.0,
                axis=1,
            )

            st.subheader("Portfolio Summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Invested (₹)", summary["total_invested"])
            c2.metric("Current Value (₹)", summary["total_current"])
            c3.metric("Total P&L (₹)", summary["total_pnl"])
            c4.metric("Risk Level", summary["risk_label"])

            if summary.get("top_holding"):
                st.info(
                    f"Top holding: **{summary['top_holding']}** "
                    f"({summary['top_holding_weight']}% of portfolio)"
                )

            st.subheader("Risk & Suggestions for Beginners")
            for issue in issues:
                st.write(f"- {issue}")

            st.subheader("Holdings Breakdown")
            st.dataframe(
                holdings.style.format({
                    "avg_price": "{:.2f}",
                    "last_price": "{:.2f}",
                    "invested_value": "{:.2f}",
                    "current_value": "{:.2f}",
                    "pnl": "{:.2f}",
                    "weight_pct": "{:.2f}",
                    "return_pct": "{:.2f}",
                }),
                use_container_width=True,
            )

            st.subheader("Visual Analysis")

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Allocation by Stock (%)**")
                alloc_df = holdings[["symbol", "weight_pct"]].set_index("symbol")
                st.bar_chart(alloc_df)

            with col_b:
                st.markdown("**P&L by Stock (₹)**")
                pnl_df = holdings[["symbol", "pnl"]].set_index("symbol")
                st.bar_chart(pnl_df)

            col_c, col_d = st.columns(2)
            with col_c:
                st.markdown("**Return % by Stock**")
                ret_df = holdings[["symbol", "return_pct"]].set_index("symbol")
                st.bar_chart(ret_df)

            with col_d:
                st.markdown("**Top Gainers & Losers (₹ P&L)**")
                top_gainers = holdings.sort_values("pnl", ascending=False).head(5)
                top_losers = holdings.sort_values("pnl").head(5)

                cg, cl = st.columns(2)
                with cg:
                    st.caption("Top Gainers")
                    st.table(
                        top_gainers[["symbol", "pnl", "return_pct"]]
                        .round({"pnl": 2, "return_pct": 2})
                    )
                with cl:
                    st.caption("Top Losers")
                    st.table(
                        top_losers[["symbol", "pnl", "return_pct"]]
                        .round({"pnl": 2, "return_pct": 2})
                    )

            # ---------- Gemini Agentic RAG: Fix My Portfolio Mistakes ----------
            st.subheader("🩺 Fix My Portfolio Mistakes (Gemini Agent)")

            if st.button("Explain my portfolio mistakes with AI"):
                with st.spinner("Asking Gemini agent via backend..."):
                    try:
                        r = requests.get(f"{BACKEND_BASE_URL}/api/portfolio-mistakes", timeout=30)
                    except Exception as e:
                        st.error(f"Could not reach backend agent: {e}")
                    else:
                        if r.status_code == 401:
                            st.error(
                                "Not authenticated in backend. Please login in the Flask app and try again."
                            )
                        elif not r.ok:
                            st.error(f"Backend error: {r.text}")
                        else:
                            agent_data = r.json()
                            if "error" in agent_data:
                                st.error(f"Agent error: {agent_data['error']}")
                            else:
                                st.markdown("#### Agent Explanation (for learning, not advice)")
                                st.write(agent_data["llm_explanation"])

                                with st.expander("Show best-practice notes used by the agent"):
                                    for bp in agent_data.get("best_practices", []):
                                        st.markdown(f"- {bp}")

            # Optional: reset button
            if st.button("🔄 Re-analyze / Refresh portfolio"):
                st.session_state.portfolio_loaded = False
                st.session_state.portfolio_summary = None
                st.session_state.portfolio_holdings = None
                st.session_state.portfolio_issues = None
                st.session_state.profile_data = None
                st.rerun()

# ----------------- TAB 2: BEGINNER STOCK CHECKER -----------------
with tab2:
    st.header("🔍 Beginner Stock Checker Agent")
    st.write(
        "Type a stock symbol (e.g., `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `AAPL`, `MSFT`).\n"
        "Data is fetched via the Flask backend using **yfinance**."
    )

    symbol = st.text_input("Enter Stock Symbol", value="RELIANCE.NS", key="stock_checker_symbol")

    if st.button("Check Stock"):
        if not symbol.strip():
            st.error("Please enter a stock symbol.")
        else:
            with st.spinner("Checking stock with backend..."):
                try:
                    resp = requests.get(
                        f"{BACKEND_BASE_URL}/api/stock-checker",
                        params={"symbol": symbol.strip()},
                        timeout=20,
                    )
                except Exception as e:
                    st.error(f"Could not connect to backend: {e}")
                else:
                    if not resp.ok:
                        st.error(f"Backend error: {resp.text}")
                    else:
                        data = resp.json()
                        if "error" in data:
                            st.error(f"Backend error: {data['error']}")
                        else:
                            st.subheader(f"Result for {data['symbol']}")

                            st.markdown("### 🏢 Company Overview")
                            st.write(f"**Name:** {data['name']}")
                            st.write(f"**Sector:** {data['sector']}")
                            st.write(f"**Industry:** {data['industry']}")
                            st.write(f"**Market Cap Class:** {data['market_cap_class']}")

                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric(
                                "Current Price",
                                f"{data['current_price']} {data['currency']}"
                                if data["current_price"] is not None else "N/A",
                            )
                            col2.metric(
                                "52W Low",
                                f"{data['fifty_two_week_low']} {data['currency']}"
                                if data["fifty_two_week_low"] is not None else "N/A",
                            )
                            col3.metric(
                                "52W High",
                                f"{data['fifty_two_week_high']} {data['currency']}"
                                if data["fifty_two_week_high"] is not None else "N/A",
                            )
                            pe_val = data["pe"]
                            col4.metric(
                                "Trailing P/E",
                                f"{pe_val:.2f}" if isinstance(pe_val, (int, float)) else "N/A",
                            )

                            col5, col6 = st.columns(2)
                            beta_val = data["beta"]
                            col5.metric(
                                "Beta",
                                f"{beta_val:.2f}" if isinstance(beta_val, (int, float)) else "N/A",
                            )
                            dy = data["dividend_yield"]
                            if isinstance(dy, (int, float)):
                                col6.metric("Dividend Yield", f"{dy * 100:.2f} %")
                            else:
                                col6.metric("Dividend Yield", "No regular dividend")

                            st.markdown("### ⚖️ Risk View (Simple)")
                            st.write(f"**Overall Risk (Price Movement):** `{data['risk_label']}`")
                            st.text(data["risk_notes"])

                            st.markdown("### 🧒 Beginner-Friendly Verdict")
                            st.write(f"**Verdict:** {data['beginner_tag']}")
                            st.write("**Why this verdict?**")
                            for r in data["beginner_reasons"]:
                                st.write(f"- {r}")

# ----------------- TAB 3: PERSONALIZED STOCK CHATBOT -----------------
with tab3:
    st.header("💬 Personalized Stock Chatbot (Stocks Only)")
    st.write(
        "Ask questions about your portfolio, stocks you hold, or investing concepts.\n"
        "This chatbot **only** talks about stocks and will not answer unrelated topics."
    )

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input("Ask something about your stocks or investing...")

    if user_input:
        # Store user message
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Call backend chatbot
        with st.chat_message("assistant"):
            with st.spinner("Thinking about your portfolio..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_BASE_URL}/api/stock-chat",
                        json={
                            "message": user_input,
                            "history": st.session_state.chat_history,
                        },
                        timeout=40,
                    )
                except Exception as e:
                    reply = f"Could not reach backend: {e}"
                else:
                    if not resp.ok:
                        reply = f"Backend error: {resp.text}"
                    else:
                        data = resp.json()
                        if "error" in data:
                            if data["error"] == "not_authenticated":
                                reply = (
                                    "You are not logged in on the backend. "
                                    "Please login in the Flask app first."
                                )
                            elif data["error"] == "gemini_not_configured":
                                reply = "Gemini agent is not configured on the backend."
                            else:
                                reply = f"Agent error: {data['error']}"
                        else:
                            reply = data.get("reply", "(No reply)")

                st.markdown(reply)

        # Save assistant reply
        st.session_state.chat_history.append({"role": "assistant", "content": reply})

    # Optional: reset chat
    if st.button("🧹 Clear chat history"):
        st.session_state.chat_history = []
        st.rerun()
