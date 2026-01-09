# Stocks API & Investment Assistant

A comprehensive stock analysis tool that combines **Zerodha Kite Connect** for portfolio management, **yfinance** for market data, and **Google Gemini** for AI-powered investment advice.

## Features

### 1. Smart Portfolio Analyzer
- **Real-time Portfolio Tracking**: Fetches live holdings from your Zerodha account.
- **Risk Analysis**: Automatically detects concentration risks (e.g., high single-stock weight, top-3 concentration).
- **AI Insights**: Uses Google Gemini to analyze your portfolio and suggest improvements (Agentic RAG).

### 2. Beginner Stock Checker
- **Stock Analysis**: Enter any stock symbol (e.g., `RELIANCE.NS`) to get a detailed overview.
- **Risk Scoring**: Calculates a risk label (Low/Medium/High) based on volatility and beta.
- **Beginner Verdict**: Provides a "Beginner-Friendly" tag with reasons (e.g., Large Cap, Low Volatility).

### 3. Personalized Stock Chatbot
- **Context-Aware**: Knows your current portfolio holdings and risk profile.
- **Focused**: Specifically designed to answer stock and investing questions.
- **Powered by Gemini**: Uses advanced LLM capabilities to provide educational answers.

## Project Structure

- **`app.py`**: The Flask backend. Handles API requests, connects to Zerodha/Gemini, and performs data analysis.
- **`frontend.py`**: The Streamlit dashboard. Provides a user-friendly interface for the tools.

## Prerequisites

- Python 3.8+
- **Zerodha Kite Connect Account**: You need an `API_KEY` and `API_SECRET`.
- **Google Gemini API Key**: Get one from [Google AI Studio](https://aistudio.google.com/).

## Installation

1.  **Clone the repository** (or download the files).

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure API Keys**:
    *   Open `app.py`.
    *   Update the following variables with your keys:
        ```python
        API_KEY = "your_zerodha_api_key"
        API_SECRET = "your_zerodha_api_secret"
        GEMINI_API_KEY = "your_gemini_api_key"
        ```
    > **Note**: For better security, it is recommended to use environment variables or a `.env` file instead of hardcoding keys.

## Usage

### 1. Start the Backend
Open a terminal and run:
```bash
python app.py
```
*   The backend will start at `http://localhost:5000`.
*   Open this URL in your browser to **Login with Zerodha**. You must login here first to generate the access token.

### 2. Start the Frontend
Open a new terminal and run:
```bash
streamlit run frontend.py
```
*   The dashboard will open in your browser (usually at `http://localhost:8501`).

## Workflow

1.  **Login**: Go to `http://localhost:5000` and click "Login with Zerodha".
2.  **Analyze**: Go to the Streamlit dashboard (`http://localhost:8501`).
3.  **Explore**:
    *   Use the **Smart Portfolio Analyzer** tab to see your risks.
    *   Use the **Beginner Stock Checker** tab to research new stocks.
    *   Chat with the **Stock Chatbot** for advice.

## Disclaimer

This tool is for educational purposes only. The "Risk Labels" and "Beginner Verdicts" are algorithmic estimates and do not constitute financial advice. Always do your own research before investing.
