import logging
import json
import os
from datetime import datetime, timedelta
from typing import Optional

from flask import Flask, request, redirect, jsonify
from kiteconnect import KiteConnect
import pandas as pd
import numpy as np
import yfinance as yf
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()


# ----------------- CONFIG & SETUP -----------------

logging.basicConfig(level=logging.DEBUG)

# Zerodha Kite credentials
API_KEY = os.getenv("API_KEY")
API_SECRET = os.getenv("API_SECRET")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # from Google AI Studio
GEMINI_MODEL_NAME = "gemini-2.0-flash"       # or "gemini-2.5-flash" if your key has it

# create a single client
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

app = Flask(__name__)
kite = KiteConnect(api_key=API_KEY)


# ----------------- BEST PRACTICES KNOWLEDGE BASE (for RAG-like retrieval) -----------------

BEST_PRACTICES_KB = {
    "high_single_stock": (
        "Single-stock concentration: Many beginner guides suggest that no single stock should be more than "
        "15–20% of your total portfolio. When one stock becomes a very large chunk, your portfolio depends too "
        "much on that one company’s fate. A bad result or news in that company can hurt your whole portfolio."
    ),
    "high_top3": (
        "Top-3 concentration: If the top 3 holdings together are more than ~50–60% of your portfolio, the "
        "portfolio is considered concentrated. Diversification works best when risk is spread across more ideas, "
        "sectors and companies."
    ),
    "few_holdings": (
        "Too few holdings: Holding only a few stocks (for example 1–3) increases risk because one mistake hurts "
        "a lot. Many educational sources suggest that beginners slowly move towards 8–15 quality holdings for "
        "better diversification, depending on capital and comfort."
    ),
    "general_diversification": (
        "General diversification: Diversification doesn’t mean buying random stocks, but building a mix of "
        "companies/sectors so that all of them don’t move together. Combining large, stable companies with some "
        "growth exposure and keeping position sizes reasonable is usually considered healthier than betting big "
        "on 1–2 ideas."
    ),
}


def detect_mistake_flags(df: pd.DataFrame, summary: dict):
    """Detect risk flags from portfolio metrics and map to KB keys."""
    flags = []

    if df.empty:
        return flags

    df_sorted = df.sort_values("weight_pct", ascending=False)
    max_weight = df_sorted["weight_pct"].iloc[0]
    top3_sum = df_sorted["weight_pct"].head(3).sum()

    if max_weight > 25:
        flags.append("high_single_stock")
    if top3_sum > 60:
        flags.append("high_top3")
    if len(df) <= 3:
        flags.append("few_holdings")

    if not flags:
        flags.append("general_diversification")

    return flags


def retrieve_best_practices(flags):
    """Retrieve best-practice paragraphs from the KB based on flags."""
    chunks = []
    for f in flags:
        text = BEST_PRACTICES_KB.get(f)
        if text:
            chunks.append(text)
    if "general_diversification" not in flags:
        chunks.append(BEST_PRACTICES_KB["general_diversification"])
    return chunks


# ----------------- SESSION HELPER -----------------

def ensure_kite_session():
    """
    Ensure that the KiteConnect instance has a valid access_token.
    1. Try profile() with current token.
    2. If fails, try loading access_token from file.
    3. If still fails, return None.
    """
    global kite

    try:
        kite.profile()
        return kite
    except Exception:
        logging.info("No valid in-memory session. Trying to load token from file...")

    try:
        with open("access_token.txt", "r") as f:
            access_token = f.read().strip()
        kite.set_access_token(access_token)
        kite.profile()
        logging.info("Session restored from access_token.txt")
        return kite
    except Exception as e:
        logging.warning(f"Could not restore session: {e}")
        return None


# ----------------- SMART PORTFOLIO ANALYZER HELPERS -----------------

def holdings_to_df(holdings):
    """Convert kite.holdings() list into a clean DataFrame with extra metrics."""
    if not holdings:
        return pd.DataFrame(columns=[
            "symbol", "quantity", "avg_price", "last_price",
            "invested_value", "current_value", "pnl", "weight_pct"
        ])

    df = pd.DataFrame(holdings)

    df["symbol"] = df["tradingsymbol"]
    df["quantity"] = df["quantity"].astype(float)
    df["avg_price"] = df["average_price"].astype(float)
    df["last_price"] = df["last_price"].astype(float)

    df["invested_value"] = df["quantity"] * df["avg_price"]
    df["current_value"] = df["quantity"] * df["last_price"]

    if "pnl" not in df.columns:
        df["pnl"] = df["current_value"] - df["invested_value"]

    total_value = df["current_value"].sum()
    if total_value > 0:
        df["weight_pct"] = df["current_value"] / total_value * 100
    else:
        df["weight_pct"] = 0.0

    return df[
        [
            "symbol", "quantity", "avg_price", "last_price",
            "invested_value", "current_value", "pnl", "weight_pct"
        ]
    ]


def analyze_portfolio(df: pd.DataFrame):
    """Return summary + simple risk analysis based on holdings DataFrame."""
    summary = {}
    issues = []

    if df.empty:
        summary["total_invested"] = 0
        summary["total_current"] = 0
        summary["total_pnl"] = 0
        summary["risk_label"] = "N/A"
        summary["top_holding"] = None
        summary["top_holding_weight"] = 0
        issues.append("No holdings found in your Zerodha account.")
        return summary, issues

    summary["total_invested"] = round(df["invested_value"].sum(), 2)
    summary["total_current"] = round(df["current_value"].sum(), 2)
    summary["total_pnl"] = round(df["pnl"].sum(), 2)

    df_sorted = df.sort_values("weight_pct", ascending=False)
    max_weight = df_sorted["weight_pct"].iloc[0]
    top3_sum = df_sorted["weight_pct"].head(3).sum()

    summary["top_holding"] = df_sorted.iloc[0]["symbol"]
    summary["top_holding_weight"] = round(max_weight, 2)

    if max_weight < 20 and top3_sum < 50:
        risk_label = "LOW to MODERATE"
    elif top3_sum < 70:
        risk_label = "MODERATE"
    else:
        risk_label = "HIGH"

    summary["risk_label"] = risk_label

    if max_weight > 25:
        issues.append(
            f"Your top holding ({summary['top_holding']}) is {summary['top_holding_weight']}% of your portfolio. "
            "This is high single-stock concentration for a beginner."
        )

    if top3_sum > 60:
        issues.append(
            f"Your top 3 holdings together make up {round(top3_sum, 2)}% of your portfolio. "
            "Your portfolio is very concentrated."
        )

    if len(df) <= 3:
        issues.append(
            "You have very few stocks. Beginners usually benefit from holding more diversified stocks/ETFs."
        )

    if not issues:
        issues.append(
            "Your portfolio looks reasonably diversified based on weight distribution. "
            "Still, always review sectors and your own risk tolerance."
        )

    return summary, issues


# ----------------- BEGINNER STOCK CHECKER HELPERS -----------------

def fetch_stock_data(symbol: str):
    """Fetch basic info and 1-year historical data for a symbol using yfinance."""
    ticker = yf.Ticker(symbol)

    info = ticker.info or {}
    if not info or "regularMarketPrice" not in info:
        raise ValueError("Could not fetch data for this symbol. Check the ticker.")

    end = datetime.today()
    start = end - timedelta(days=365)
    hist = ticker.history(start=start, end=end)

    return info, hist


def classify_market_cap(market_cap: Optional[float]):
    """Classify company size roughly (in USD)."""
    if market_cap is None or (isinstance(market_cap, float) and np.isnan(market_cap)):
        return "Unknown size"
    if market_cap >= 20e9:
        return "Large Cap"
    elif market_cap >= 2e9:
        return "Mid Cap"
    else:
        return "Small Cap"


def compute_risk_label_for_stock(hist: pd.DataFrame, beta: Optional[float]):
    """Compute a simple risk label using volatility and beta."""
    if hist is None or hist.empty:
        return "UNKNOWN", "Not enough price history available."

    hist = hist.copy()
    hist["returns"] = hist["Close"].pct_change()
    daily_vol = hist["returns"].std()
    annual_vol = daily_vol * np.sqrt(252) if daily_vol is not None else None

    notes = []

    if annual_vol is None or np.isnan(annual_vol):
        vol_label = "Unknown"
        notes.append("Not enough data to compute volatility.")
    else:
        if annual_vol < 0.20:
            vol_label = "Low"
            notes.append("Price volatility is relatively low, which is calmer for beginners.")
        elif annual_vol < 0.35:
            vol_label = "Medium"
            notes.append("Price volatility is moderate. Expect some ups and downs.")
        else:
            vol_label = "High"
            notes.append("Price volatility is high. This stock can move sharply, which is risky for beginners.")

    if beta is not None and not np.isnan(beta):
        if beta < 0.9:
            notes.append("Beta is below 0.9, so it tends to move less than the overall market.")
        elif beta <= 1.2:
            notes.append("Beta is around 1, similar to overall market movement.")
        else:
            notes.append("Beta is above 1.2, so it tends to move more than the market (more sensitive).")

    if vol_label == "Low":
        overall = "LOW"
    elif vol_label == "Medium":
        overall = "MEDIUM"
    elif vol_label == "High":
        overall = "HIGH"
    else:
        overall = "UNKNOWN"

    return overall, "\n".join(notes)


def beginner_friendly_tag(risk_label: str, cap_class: str, pe: Optional[float]):
    """Return a beginner-friendliness tag + explanation."""
    reasons = []
    score = 0

    if cap_class == "Large Cap":
        score += 2
        reasons.append("It is a large-cap company, usually more stable and well-established.")
    elif cap_class == "Mid Cap":
        score += 1
        reasons.append("It is a mid-cap company, with a balance of growth and risk.")
    elif cap_class == "Small Cap":
        score -= 1
        reasons.append("It is a small-cap company, which can be more volatile and risky for beginners.")

    if risk_label == "LOW":
        score += 2
        reasons.append("The price risk level looks relatively low.")
    elif risk_label == "MEDIUM":
        reasons.append("The price risk level is moderate.")
    elif risk_label == "HIGH":
        score -= 2
        reasons.append("The price risk level is high, which is challenging for beginners.")

    if pe is not None and not np.isnan(pe) and pe > 0:
        if pe < 10:
            reasons.append("The P/E ratio is quite low. It might be undervalued or facing some issues.")
        elif 10 <= pe <= 30:
            score += 1
            reasons.append("The P/E ratio is in a reasonable range for many stable companies.")
        elif pe > 40:
            score -= 1
            reasons.append("The P/E ratio is very high, so the stock might be expensive or priced for strong growth.")
    else:
        reasons.append("P/E ratio is not clearly available or not meaningful.")

    if score >= 3:
        label = "✅ Beginner-friendly (for long-term, after own research)"
    elif score >= 1:
        label = "⚠️ Okay, but understand the risks before investing"
    else:
        label = "❌ High-risk choice for beginners"

    return label, reasons


# ----------------- ROUTES -----------------

@app.route("/")
def home():
    # You can keep the CSS in a separate string or file for cleanliness
    return """
    <html>
        <head>
            <style>
                body { font-family: sans-serif; display: flex; justify-content: center; align-items: center; height: 100vh; background: #f4f6f8; margin: 0; }
                .card { background: white; padding: 2rem; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; width: 300px; }
                h2 { color: #333; margin-top: 0; }
                a { display: inline-block; background: #387ed1; color: white; padding: 10px 20px; text-decoration: none; border-radius: 4px; margin-top: 10px; }
                a:hover { background: #2b61a3; }
                hr { border: 0; border-top: 1px solid #eee; margin: 20px 0; }
            </style>
        </head>
        <body>
            <div class="card">
                <h2>Investing Assistant</h2>
                <p>Backend Service (Flask)</p>
                <a href="/login">Login with Zerodha</a>
                <hr>
            </div>
        </body>
    </html>
    """

@app.route("/login")
def login():
    login_url = kite.login_url()
    return redirect(login_url)


@app.route("/kite/callback")
def kite_callback():
    request_token = request.args.get("request_token")
    status = request.args.get("status")

    if status != "success" or not request_token:
        return "Login failed or no request_token", 400

    try:
        session_data = kite.generate_session(request_token, api_secret=API_SECRET)
        access_token = session_data["access_token"]
        kite.set_access_token(access_token)

        with open("access_token.txt", "w") as f:
            f.write(access_token)

        logging.info(f"Access token generated and saved: {access_token}")

        return """
        <center>
        <h2>Login Successful ✅</h2>
        <p>Access token generated and saved.</p>
        </center>
        """

    except Exception as e:
        logging.exception("Error while generating session")
        return f"Error while generating session: {e}", 500


# ---------- BASIC KITE DATA ROUTES (HTML) ----------

@app.route("/holdings")
def holdings_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    try:
        data = client.holdings()
        return f"<h2>Holdings</h2><pre>{json.dumps(data, indent=2)}</pre>"
    except Exception as e:
        logging.exception("Error fetching holdings")
        return f"Error fetching holdings: {e}", 500


@app.route("/positions")
def positions_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    try:
        data = client.positions()
        return f"<h2>Positions</h2><pre>{json.dumps(data, indent=2)}</pre>"
    except Exception as e:
        logging.exception("Error fetching positions")
        return f"Error fetching positions: {e}", 500


@app.route("/margins")
def margins_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    try:
        data = client.margins()
        return f"<h2>Margins</h2><pre>{json.dumps(data, indent=2)}</pre>"
    except Exception as e:
        logging.exception("Error fetching margins")
        return f"Error fetching margins: {e}", 500


@app.route("/profile")
def profile_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    try:
        data = client.profile()
        return f"<h2>Profile</h2><pre>{json.dumps(data, indent=2)}</pre>"
    except Exception as e:
        logging.exception("Error fetching profile")
        return f"Error fetching profile: {e}", 500


@app.route("/orders")
def orders_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    try:
        data = client.orders()
        return f"<h2>Orders</h2><pre>{json.dumps(data, indent=2)}</pre>"
    except Exception as e:
        logging.exception("Error fetching orders")
        return f"Error fetching orders: {e}", 500


@app.route("/trades")
def trades_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    try:
        data = client.trades()
        return f"<h2>Trades</h2><pre>{json.dumps(data, indent=2)}</pre>"
    except Exception as e:
        logging.exception("Error fetching trades")
        return f"Error fetching trades: {e}", 500


@app.route("/ltp")
def ltp_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    symbol = request.args.get("symbol", "NSE:RELIANCE")
    try:
        data = client.ltp([symbol])
        return f"<h2>LTP for {symbol}</h2><pre>{json.dumps(data, indent=2)}</pre>"
    except Exception as e:
        logging.exception("Error fetching LTP")
        return f"Error fetching LTP: {e}", 500


@app.route("/quote")
def quote_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    symbol = request.args.get("symbol", "NSE:RELIANCE")
    try:
        data = client.quote([symbol])
        return f"<h2>Quote for {symbol}</h2><pre>{json.dumps(data, indent=2)}</pre>"
    except Exception as e:
        logging.exception("Error fetching quote")
        return f"Error fetching quote: {e}", 500


@app.route("/instruments")
@app.route("/instruments/<exchange>")
def instruments_html(exchange=None):
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    try:
        if exchange:
            data = client.instruments(exchange)
            title = f"Instruments - {exchange}"
        else:
            data = client.instruments()
            title = "All Instruments"

        snippet = data[:100]
        return f"<h2>{title}</h2><pre>{json.dumps(snippet, indent=2)}\n\nShowing first 100 only...</pre>"
    except Exception as e:
        logging.exception("Error fetching instruments")
        return f"Error fetching instruments: {e}", 500


# ---------- SMART PORTFOLIO ANALYZER (HTML VIEW) ----------

@app.route("/smart-portfolio")
def smart_portfolio_html():
    client = ensure_kite_session()
    if client is None:
        return redirect("/login")
    try:
        holdings = client.holdings()
        df = holdings_to_df(holdings)
        summary, issues = analyze_portfolio(df)

        html = "<h2>Smart Portfolio Analyzer (Beginner-Friendly)</h2>"

        html += "<h3>Portfolio Summary</h3><ul>"
        html += f"<li>Total Invested: ₹{summary['total_invested']}</li>"
        html += f"<li>Current Value: ₹{summary['total_current']}</li>"
        html += f"<li>Total P&L: ₹{summary['total_pnl']}</li>"
        html += f"<li>Risk Level (Basic): {summary['risk_label']}</li>"
        if summary.get("top_holding"):
            html += f"<li>Top Holding: {summary['top_holding']} ({summary['top_holding_weight']}% of portfolio)</li>"
        html += "</ul>"

        html += "<h3>Risk & Suggestions for Beginners</h3><ul>"
        for issue in issues:
            html += f"<li>{issue}</li>"
        html += "</ul>"

        html += "<h3>Holdings Breakdown</h3>"
        if df.empty:
            html += "<p>No holdings to display.</p>"
        else:
            html += "<pre>" + df.to_string(index=False) + "</pre>"

        return html

    except Exception as e:
        logging.exception("Error in smart portfolio analysis")
        return f"Error while analyzing portfolio: {e}", 500


# ---------- SMART PORTFOLIO ANALYZER (JSON API) ----------

@app.route("/api/smart-portfolio")
def api_smart_portfolio():
    client = ensure_kite_session()
    if client is None:
        return jsonify({"error": "not_authenticated"}), 401
    try:
        holdings = client.holdings()
        df = holdings_to_df(holdings)
        summary, issues = analyze_portfolio(df)
        return jsonify({
            "summary": summary,
            "issues": issues,
            "holdings": df.to_dict(orient="records"),
        })
    except Exception as e:
        logging.exception("Error in API smart portfolio analysis")
        return jsonify({"error": str(e)}), 500


# ---------- PROFILE (JSON API) ----------

@app.route("/api/profile")
def api_profile():
    client = ensure_kite_session()
    if client is None:
        return jsonify({"error": "not_authenticated"}), 401
    try:
        data = client.profile()
        return jsonify(data)
    except Exception as e:
        logging.exception("Error fetching profile in API")
        return jsonify({"error": str(e)}), 500


# ---------- BEGINNER STOCK CHECKER (JSON API) ----------

@app.route("/api/stock-checker")
def api_stock_checker():
    symbol = request.args.get("symbol", "").strip()
    if not symbol:
        return jsonify({"error": "symbol_required"}), 400
    try:
        info, hist = fetch_stock_data(symbol)
        name = info.get("longName") or info.get("shortName") or symbol
        sector = info.get("sector", "Unknown")
        industry = info.get("industry", "Unknown")
        market_cap = info.get("marketCap")
        current_price = info.get("regularMarketPrice")
        currency = info.get("currency", "N/A")
        pe = info.get("trailingPE")
        beta = info.get("beta")
        div_yield = info.get("dividendYield")
        fifty_two_wk_high = info.get("fiftyTwoWeekHigh")
        fifty_two_wk_low = info.get("fiftyTwoWeekLow")

        cap_class = classify_market_cap(market_cap)
        risk_label, risk_notes = compute_risk_label_for_stock(hist, beta)
        beginner_tag, beginner_reasons = beginner_friendly_tag(risk_label, cap_class, pe)

        return jsonify({
            "symbol": symbol,
            "name": name,
            "sector": sector,
            "industry": industry,
            "market_cap_class": cap_class,
            "current_price": current_price,
            "currency": currency,
            "pe": pe,
            "beta": beta,
            "dividend_yield": div_yield,
            "fifty_two_week_low": fifty_two_wk_low,
            "fifty_two_week_high": fifty_two_wk_high,
            "risk_label": risk_label,
            "risk_notes": risk_notes,
            "beginner_tag": beginner_tag,
            "beginner_reasons": beginner_reasons,
        })
    except Exception as e:
        logging.exception("Error in API stock checker")
        return jsonify({"error": str(e)}), 500


# ---------- FIX MY PORTFOLIO MISTAKES (Gemini Agentic RAG) ----------

@app.route("/api/portfolio-mistakes")
def api_portfolio_mistakes():
    if gemini_client is None:
        return jsonify({"error": "gemini_not_configured"}), 500

    client = ensure_kite_session()
    if client is None:
        return jsonify({"error": "not_authenticated"}), 401

    try:
        holdings = client.holdings()
        df = holdings_to_df(holdings)
        summary, issues = analyze_portfolio(df)

        flags = detect_mistake_flags(df, summary)
        best_practice_chunks = retrieve_best_practices(flags)

        prompt = f"""
You are a beginner-friendly investment educator. You MUST NOT give direct buy/sell calls or specific stock tips.

The user has a stock portfolio. You are given:
1) A numeric summary of their portfolio.
2) A list of detected risk issues.
3) Some generic best-practice education text.

Your job:
- Explain in very simple language why this portfolio might be risky for a beginner.
- Highlight at most 3 main "mistakes" or risk points.
- Suggest general ways to improve diversification and risk management (no ticker names, no buy/sell calls).

PORTFOLIO SUMMARY (JSON):
{json.dumps(summary, indent=2)}

DETECTED ISSUES (LIST):
{json.dumps(issues, indent=2)}

EDUCATIONAL BEST-PRACTICE NOTES:
{json.dumps(best_practice_chunks, indent=2)}

Write the answer in 3 sections:

1. **Overview of Risk** — 2-3 sentences.
2. **Main Problems to Note** — bullet points.
3. **General Improvement Ideas for Beginners** — bullet points, no stock-specific advice.
"""

        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )

        llm_explanation = resp.text

        return jsonify({
            "summary": summary,
            "issues": issues,
            "flags": flags,
            "best_practices": best_practice_chunks,
            "llm_explanation": llm_explanation,
        })

    except Exception as e:
        logging.exception("Error in API portfolio mistakes agent")
        return jsonify({"error": str(e)}), 500

@app.route("/api/stock-chat", methods=["POST"])
def api_stock_chat():
    """
    Personalized chatbot for the user's portfolio.
    - Only talks about stocks / investing.
    - Uses current holdings + summary as context.
    - No direct buy/sell/hold advice.
    """
    # Make sure Gemini is configured
    try:
        gemini_client  # just to reference, will fail if not defined
    except NameError:
        return jsonify({"error": "gemini_not_configured"}), 500

    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    history = data.get("history") or []

    if not user_message:
        return jsonify({"error": "empty_message"}), 400

    client = ensure_kite_session()
    if client is None:
        return jsonify({"error": "not_authenticated"}), 401

    try:
        # 1) Get latest holdings and summary
        holdings = client.holdings()
        df = holdings_to_df(holdings)
        summary, issues = analyze_portfolio(df)

        # Limit holdings length in prompt (top 15 by weight)
        df_sorted = df.sort_values("weight_pct", ascending=False)
        df_limited = df_sorted.head(15)

        portfolio_context = {
            "summary": summary,
            "issues": issues,
            "holdings_top15": df_limited.to_dict(orient="records"),
        }

        # 2) Turn history into text (last 6 messages)
        history_text = ""
        for turn in history[-6:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            role_tag = "USER" if role == "user" else "ASSISTANT"
            history_text += f"{role_tag}: {content}\n"

        # 3) Build prompt for Gemini
        prompt = f"""
You are a personalized stock-focused chatbot for a beginner investor.

STRICT RULES (very important):
- You ONLY answer questions about stocks, stock market basics, the user's holdings, or general investing concepts.
- If the user asks about anything unrelated to investing/stocks, reply exactly:
  "I can only help with questions about stocks and your portfolio."
- NEVER give direct buy/sell/hold recommendations or price targets.
- Do not say things like "you should buy", "you must sell", "enter now", etc.
- You may explain risks, concepts, diversification, and how things work in general.

The user's current portfolio data is below (JSON). Use it to personalise answers.
Do not invent extra positions.

PORTFOLIO CONTEXT:
{json.dumps(portfolio_context, indent=2)}

Conversation so far:
{history_text}

User question: {user_message}

Now answer in simple English, at most 2–3 short paragraphs or bullet lists.
Remember: ONLY talk about stocks/investing, and NEVER give direct trading advice.
"""

        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )

        llm_reply = resp.text

        return jsonify({"reply": llm_reply})

    except Exception as e:
        logging.exception("Error in stock-chat agent")
        return jsonify({"error": str(e)}), 500
# ----------------- MAIN ENTRY -----------------

if __name__ == "__main__":
    # In your Zerodha app, set Redirect URL to:
    # http://localhost:5000/kite/callback
    app.run(host="0.0.0.0", port=5000, debug=True)
