import time
import re
import html
import urllib.parse
import datetime
import pytz
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import xml.etree.ElementTree as ET
import streamlit as st

st.set_page_config(page_title="BSE Intraday Top 3", page_icon="📈", layout="centered")

BSE_WATCHLIST = [
    "RELIANCE.BO", "TCS.BO", "HDFCBANK.BO", "ICICIBANK.BO", "BHARTIARTL.BO",
    "SBIN.BO", "INFY.BO", "LICI.BO", "ITC.BO", "HINDUNILVR.BO",
    "LT.BO", "BAJFINANCE.BO", "HCLTECH.BO", "MARUTI.BO", "SUNPHARMA.BO",
    "ADANIPORTS.BO", "KOTAKBANK.BO", "TITAN.BO", "ONGC.BO", "TATAMOTORS.BO",
    "NTPC.BO", "AXISBANK.BO", "ULTRACEMCO.BO", "M&M.BO", "ASIANPAINT.BO",
    "POWERGRID.BO", "BAJAJFINSV.BO", "WIPRO.BO", "NESTLEIND.BO", "TATASTEEL.BO"
]

POSITIVE_WORDS = {
    "surge", "surges", "gain", "gains", "profit", "profits", "beat", "beats",
    "growth", "win", "wins", "order", "orders", "upgrade", "bullish", "rally",
    "expansion", "dividend", "partnership", "approval", "rise", "rises", "high",
    "strong", "outperform", "buy", "boost", "record"
}

NEGATIVE_WORDS = {
    "drop", "drops", "loss", "losses", "fall", "falls", "miss", "misses",
    "downgrade", "bearish", "probe", "fine", "penalty", "lawsuit", "delay",
    "slump", "cut", "cuts", "debt", "fraud", "resign", "weak", "decline",
    "sell", "crash", "warning", "investigation"
}


def sanitize_text(raw_text: str) -> str:
    clean = html.unescape(raw_text)
    clean = re.sub(r" - [^-]+$", "", clean)
    clean = re.sub(r"http\S+", "", clean)
    clean = re.sub(r"[^a-zA-Z0-9\s\.\-%]", " ", clean)
    return re.sub(r"\s+", " ", clean).strip()


def fetch_sanitized_news(search_query: str) -> dict:
    encoded_query = urllib.parse.quote_plus(search_query)
    url = f"https://google.com{encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        resp = requests.get(url, timeout=8)
        root = ET.fromstring(resp.content)
        seen_titles = set()
        sanitized_headlines = []
        sentiment_score = 0

        for item in root.findall(".//item")[:8]:
            title_el = item.find("title")
            if title_el is None or not title_el.text:
                continue
            clean_title = sanitize_text(title_el.text)
            lower_title = clean_title.lower()
            if lower_title in seen_titles or len(clean_title) < 10:
                continue
            seen_titles.add(lower_title)
            sanitized_headlines.append(clean_title)

            words = set(re.findall(r"[a-z]+", lower_title))
            sentiment_score += len(words & POSITIVE_WORDS)
            sentiment_score -= len(words & NEGATIVE_WORDS)

        top_headline = sanitized_headlines[0] if sanitized_headlines else "No major recent headlines"
        return {"news_score": sentiment_score, "top_headline": top_headline}
    except Exception:
        return {"news_score": 0, "top_headline": "News feed unavailable"}


def fetch_intraday_candles(ticker: str) -> pd.DataFrame:
    try:
        df = yf.download(ticker, period="5d", interval="5m", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df.dropna()
    except Exception:
        return pd.DataFrame()


def analyze_market_sentiment() -> dict:
    df = fetch_intraday_candles("^BSESN")
    macro_news = fetch_sanitized_news("BSE Sensex Indian stock market today")

    if len(df) < 25:
        return {
            "mood": "NEUTRAL",
            "sensex_price": 0.0,
            "change_pct": 0.0,
            "top_news": macro_news["top_headline"]
        }

    close = df["Close"]
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()

    latest_price = float(close.iloc[-1])
    today_date = df.index[-1].date()
    today_df = df[df.index.date == today_date]
    day_open = float(today_df["Open"].iloc[0]) if not today_df.empty else float(close.iloc[-20])
    change_pct = ((latest_price - day_open) / day_open) * 100

    bullish_chart = float(ema_9.iloc[-1]) > float(ema_21.iloc[-1]) and change_pct > 0.15
    bearish_chart = float(ema_9.iloc[-1]) < float(ema_21.iloc[-1]) and change_pct < -0.15

    if bullish_chart and macro_news["news_score"] >= 0:
        mood = "BULLISH"
    elif bearish_chart and macro_news["news_score"] <= 0:
        mood = "BEARISH"
    else:
        mood = "MIXED / SIDEWAYS"

    return {
        "mood": mood,
        "sensex_price": round(latest_price, 2),
        "change_pct": round(change_pct, 2),
        "top_news": macro_news["top_headline"]
    }


def analyze_stock_technicals(df: pd.DataFrame) -> dict:
    if len(df) < 35:
        return {"signal": "NEUTRAL", "tech_score": 0.0}

    df = df.copy()
    close = df["Close"]
    volume = df["Volume"]

    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()

    df["Date"] = df.index.date
    df["TP"] = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["TP_Vol"] = df["TP"] * df["Volume"]
    cum_tp_vol = df.groupby("Date")["TP_Vol"].cumsum()
    cum_vol = df.groupby("Date")["Volume"].cumsum()
    vwap = np.where(cum_vol > 0, cum_tp_vol / cum_vol, close)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = (-delta.clip(upper=0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()

    avg_vol = float(volume.iloc[-21:-1].mean())
    latest_vol = float(volume.iloc[-1])
    vol_ratio = (latest_vol / avg_vol) if avg_vol > 0 else 1.0

    latest_close = float(close.iloc[-1])
    latest_vwap = float(vwap[-1])
    latest_ema9 = float(ema_9.iloc[-1])
    latest_ema21 = float(ema_21.iloc[-1])
    latest_rsi = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else 50.0
    latest_macd = float(macd_line.iloc[-1])
    latest_sig = float(signal_line.iloc[-1])

    bull_points = 0.0
    if latest_close > latest_vwap:
        bull_points += 2.0
    if latest_ema9 > latest_ema21:
        bull_points += 2.0
    if latest_macd > latest_sig:
        bull_points += 1.5
    if 52 <= latest_rsi <= 72:
        bull_points += 1.5
    if vol_ratio >= 1.2:
        bull_points += min(vol_ratio, 2.5)

    bear_points = 0.0
    if latest_close < latest_vwap:
        bear_points += 2.0
    if latest_ema9 < latest_ema21:
        bear_points += 2.0
    if latest_macd < latest_sig:
        bear_points += 1.5
    if 28 <= latest_rsi <= 48:
        bear_points += 1.5
    if vol_ratio >= 1.2:
        bear_points += min(vol_ratio, 2.5)

    signal = "NEUTRAL"
    tech_score = 0.0

    if bull_points >= 5.5 and bull_points > bear_points:
        signal = "BUY SETUP"
        tech_score = bull_points
    elif bear_points >= 5.5 and bear_points > bull_points:
        signal = "SELL SETUP"
        tech_score = bear_points

    return {
        "signal": signal,
        "tech_score": round(tech_score, 2),
        "price": round(latest_close, 2),
        "vwap": round(latest_vwap, 2),
        "rsi": round(latest_rsi, 1),
        "macd_status": "Bullish" if latest_macd > latest_sig else "Bearish",
        "vol_ratio": round(vol_ratio, 2)
    }


st.title("📈 BSE Intraday Top 3")
st.caption("Cloud Technical Chart & Sanitized News Scanner (Works with PC Off)")

col_btn, col_toggle = st.columns([1, 1])
with col_btn:
    scan_now = st.button("🔄 Scan Now", use_container_width=True, type="primary")
with col_toggle:
    auto_refresh = st.toggle("Auto-Refresh (10m)", value=False)

ist = pytz.timezone("Asia/Kolkata")
st.write(f"**Last Checked:** {datetime.datetime.now(ist).strftime('%I:%M:%S %p IST')}")

with st.spinner("Analyzing BSE Sensex, technical indicators & market news..."):
    market = analyze_market_sentiment()

    m1, m2 = st.columns(2)
    m1.metric("BSE Sensex", f"{market['sensex_price']:,.0f}", f"{market['change_pct']}%")
    m2.metric("Market Mood", market["mood"])
    st.info(f"**Top Market Headline:** {market['top_news']}")

    candidates = []
    progress_bar = st.progress(0)
    for idx, ticker in enumerate(BSE_WATCHLIST):
        progress_bar.progress((idx + 1) / len(BSE_WATCHLIST))
        df = fetch_intraday_candles(ticker)
        tech = analyze_stock_technicals(df)

        if tech["signal"] == "NEUTRAL":
            continue

        company_name = ticker.replace(".BO", "")
        news = fetch_sanitized_news(f"{company_name} share price BSE India")

        if "BUY" in tech["signal"] and news["news_score"] <= -2:
            continue
        if "SELL" in tech["signal"] and news["news_score"] >= 2:
            continue

        alignment_bonus = 0.0
        if "BUY" in tech["signal"] and market["mood"] == "BULLISH":
            alignment_bonus += 1.0
        elif "SELL" in tech["signal"] and market["mood"] == "BEARISH":
            alignment_bonus += 1.0

        final_priority = round(tech["tech_score"] + alignment_bonus + abs(news["news_score"]) * 0.4, 2)
        candidates.append({
            "ticker": company_name,
            "signal": tech["signal"],
            "price": tech["price"],
            "vwap": tech["vwap"],
            "rsi": tech["rsi"],
            "macd": tech["macd_status"],
            "vol_ratio": tech["vol_ratio"],
            "news_score": news["news_score"],
            "top_headline": news["top_headline"],
            "priority_score": final_priority
        })
    progress_bar.empty()

    top_3 = sorted(candidates, key=lambda x: x["priority_score"], reverse=True)[:3]

    st.subheader("🎯 Top 3 Priority Watchlist")
    if not top_3:
        st.warning("No high-conviction technical + news setups found right now. Tap Scan Now in 10 minutes.")
    else:
        for rank, stock in enumerate(top_3, start=1):
