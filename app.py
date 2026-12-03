import os
import json
import re
import html
import urllib.parse
import datetime
import pytz
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
import xml.etree.ElementTree as ET

st.set_page_config(page_title="BSE Intraday Buy Tracker", page_icon="📈", layout="centered")

IST = pytz.timezone("Asia/Kolkata")
STATE_FILE = "daily_signals.json"

BSE_WATCHLIST = list(dict.fromkeys([
    "RELIANCE.BO", "TCS.BO", "HDFCBANK.BO", "ICICIBANK.BO", "BHARTIARTL.BO",
    "SBIN.BO", "INFY.BO", "LICI.BO", "ITC.BO", "HINDUNILVR.BO",
    "LT.BO", "BAJFINANCE.BO", "HCLTECH.BO", "MARUTI.BO", "SUNPHARMA.BO",
    "ADANIPORTS.BO", "KOTAKBANK.BO", "TITAN.BO", "ONGC.BO", "TMCV.BO",
    "TMPV.BO", "AXISBANK.BO", "NTPC.BO", "ULTRACEMCO.BO", "M&M.BO",
    "ASIANPAINT.BO", "POWERGRID.BO", "BAJAJFINSV.BO", "WIPRO.BO",
    "NESTLEIND.BO", "TATASTEEL.BO"
]))

NEWS_NAME_MAP = {
    "TMCV": "Tata Motors Commercial Vehicles",
    "TMPV": "Tata Motors Passenger Vehicles",
    "M&M": "Mahindra & Mahindra",
}

POS = {
    "surge", "gain", "profit", "beat", "growth", "win", "order", "upgrade",
    "bullish", "rally", "dividend", "approval", "rise", "high", "strong",
    "buy", "boost", "record"
}
NEG = {
    "drop", "loss", "fall", "miss", "downgrade", "bearish", "probe", "fine",
    "penalty", "lawsuit", "delay", "slump", "cut", "debt", "fraud", "resign",
    "weak", "sell", "crash", "warning"
}


def get_today_ist() -> str:
    return datetime.datetime.now(IST).strftime("%Y-%m-%d")


def load_daily_signals(today_str: str) -> dict:
    # 1. Check session_state first; reset if date changed
    if "daily_tracker" in st.session_state:
        if st.session_state["daily_tracker"].get("date") == today_str:
            return st.session_state["daily_tracker"]["signals"]
        else:
            st.session_state["daily_tracker"] = {"date": today_str, "signals": {}}

    # 2. Check disk backup so browser reloads keep today's locked picks
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("date") == today_str:
                st.session_state["daily_tracker"] = data
                return data.get("signals", {})
        except Exception:
            pass

    # 3. Fresh day reset
    fresh = {"date": today_str, "signals": {}}
    st.session_state["daily_tracker"] = fresh
    save_daily_signals(today_str, {})
    return {}


def save_daily_signals(today_str: str, signals: dict) -> None:
    payload = {"date": today_str, "signals": signals}
    st.session_state["daily_tracker"] = payload
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except Exception:
        pass


def sanitize_text(text: str) -> str:
    clean = re.sub(r" - [^-]+$", "", html.unescape(text))
    clean = re.sub(r"[^a-zA-Z0-9\s\.\-%]", " ", re.sub(r"http\S+", "", clean))
    return re.sub(r"\s+", " ", clean).strip()


@st.cache_data(ttl=180, show_spinner=False)
def fetch_news(query: str, ticker: str = "") -> dict:
    raw_titles = []

    # Primary: Yahoo Finance built-in news (cloud-IP safe)
    if ticker:
        try:
            for item in (yf.Ticker(ticker).news or [])[:8]:
                t = item.get("title") or item.get("content", {}).get("title", "")
                if t:
                    raw_titles.append(t)
        except Exception:
            pass

    # Fallback: Bing News RSS
    if not raw_titles:
        try:
            q = urllib.parse.quote_plus(query)
            url = f"https://bing.com{q}&format=rss"
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                timeout=8
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:8]:
                t = item.find("title")
                if t is not None and t.text:
                    raw_titles.append(t.text)
        except Exception:
            pass

    seen, headlines, score = set(), [], 0
    for title_text in raw_titles:
        clean = sanitize_text(title_text)
        low = clean.lower()
        if low in seen or len(clean) < 10:
            continue
        seen.add(low)
        headlines.append(clean)
        words = set(re.findall(r"[a-z]+", low))
        score += len(words & POS) - len(words & NEG)

    return {
        "score": score,
        "headline": headlines[0] if headlines else "No recent headlines"
    }


@st.cache_data(ttl=60, show_spinner=False)
def fetch_all_candles(tickers: tuple[str, ...]) -> pd.DataFrame:
    try:
        return yf.download(
            list(tickers),
            period="5d",
            interval="5m",
            group_by="ticker",
            progress=False,
            threads=True
        )
    except Exception:
        return pd.DataFrame()


def extract_ticker_df(raw_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame()
    try:
        if isinstance(raw_df.columns, pd.MultiIndex):
            if ticker not in raw_df.columns.get_level_values(0):
                return pd.DataFrame()
            df = raw_df[ticker].copy()
        else:
            df = raw_df.copy()

        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        if df.empty:
            return df

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df.index = df.index.tz_convert(IST)
        return df
    except Exception:
        return pd.DataFrame()


def get_market_mood(raw_df: pd.DataFrame) -> dict:
    df = extract_ticker_df(raw_df, "^BSESN")
    news = fetch_news("BSE Sensex Indian stock market today", "^BSESN")
    if len(df) < 25:
        return {"mood": "NEUTRAL", "price": 0.0, "pct": 0.0, "headline": news["headline"]}

    close = df["Close"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    price = float(close.iloc[-1])

    today_df = df[df.index.date == df.index[-1].date()]
    day_open = float(today_df["Open"].iloc[0]) if not today_df.empty else float(close.iloc[-20])
    pct = ((price - day_open) / day_open) * 100 if day_open > 0 else 0.0

    if float(ema9.iloc[-1]) > float(ema21.iloc[-1]) and pct > 0.15 and news["score"] >= 0:
        mood = "BULLISH"
    elif float(ema9.iloc[-1]) < float(ema21.iloc[-1]) and pct < -0.15 and news["score"] <= 0:
        mood = "BEARISH"
    else:
        mood = "MIXED / SIDEWAYS"

    return {
        "mood": mood,
        "price": round(price, 2),
        "pct": round(pct, 2),
        "headline": news["headline"]
    }


def analyze_stock_buy_only(ticker: str, raw_df: pd.DataFrame, market_mood: str):
    df = extract_ticker_df(raw_df, ticker)
    if len(df) < 40:
        return None

    open_p, high, low, close, vol = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    # 1. Core Trend & Institutional Value (VWAP + EMAs)
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    tp_vol = ((high + low + close) / 3.0) * vol
    cum_vol = vol.groupby(df.index.date).cumsum()
    vwap = pd.Series(
        np.where(cum_vol > 0, tp_vol.groupby(df.index.date).cumsum() / cum_vol, close),
        index=df.index
    )

    # 2. Momentum & Acceleration (RSI slope + MACD histogram expansion)
    delta = close.diff()
    rs = delta.clip(lower=0).rolling(14).mean() / (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    rsi_now = float(rsi_series.iloc[-1]) if not np.isnan(rsi_series.iloc[-1]) else 50.0
    rsi_prev = float(rsi_series.iloc[-2]) if not np.isnan(rsi_series.iloc[-2]) else 50.0

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    hist_now = float(macd.iloc[-1] - sig.iloc[-1])
    hist_prev = float(macd.iloc[-2] - sig.iloc[-2])

    # 3. Volatility & ATR
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    px = float(close.iloc[-1])
    if np.isnan(atr) or atr <= 0:
        atr = px * 0.005

    # 4. Completed Candle Price Action & Directional Volume (iloc[-2])
    c_open = float(open_p.iloc[-2])
    c_high = float(high.iloc[-2])
    c_low = float(low.iloc[-2])
    c_close = float(close.iloc[-2])
    c_range = c_high - c_low

    is_green_candle = c_close > c_open
    close_near_high = ((c_close - c_low) / c_range >= 0.65) if c_range > 0 else False

    avg_vol = float(vol.iloc[-22:-2].mean())
    vol_ratio = float(vol.iloc[-2]) / avg_vol if avg_vol > 0 else 1.0

    # 5. Institutional Guardrails (Prevent Buying Exhausted Tops)
    vw = float(vwap.iloc[-1])
    e9, e21 = float(ema9.iloc[-1]), float(ema21.iloc[-1])
    vwap_dist_pct = ((px - vw) / vw) * 100 if vw > 0 else 0.0

    recent_low = float(low.iloc[-6:-1].min())
    prior_low = float(low.iloc[-12:-6].min())
    higher_low = recent_low > prior_low

    if not (is_green_candle and close_near_high):
        return None
    if not (0.05 <= vwap_dist_pct <= 1.20):
        return None
    if not (e9 > e21 and px >= e9):
        return None
    if not (hist_now > 0 and hist_now > hist_prev and rsi_now > rsi_prev):
        return None
    if not (55.0 <= rsi_now <= 68.0):
        return None

    # 6. Multi-Factor Scoring
    bull = 4.0
    reasons = [
        f"Controlled pullback zone: trading {vwap_dist_pct:.2f}% above VWAP (₹{vw:.2f}) without being overextended.",
        "Strong green candle closed in the top 35% of its range, confirming active institutional buying.",
