import datetime
import html
import json
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytz
import requests
import streamlit as st
import yfinance as yf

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

ALL_TICKERS = tuple(dict.fromkeys((*BSE_WATCHLIST, "^BSESN")))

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


def save_daily_signals(today_str: str, signals: dict) -> None:
    payload = {"date": today_str, "signals": signals}
    st.session_state["daily_tracker"] = payload
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except Exception:
        pass


def load_daily_signals(today_str: str) -> dict:
    # 1. Check session_state first; reset if date changed
    if "daily_tracker" in st.session_state:
        if st.session_state["daily_tracker"].get("date") == today_str:
            return st.session_state["daily_tracker"]["signals"]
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


def sanitize_text(text: str) -> str:
    clean = re.sub(r" - [^-]+$", "", html.unescape(text))
    clean = re.sub(r"[^a-zA-Z0-9\s\.\-%]", " ", re.sub(r"http\S+", "", clean))
    return re.sub(r"\s+", " ", clean).strip()


@st.cache_data(ttl=180, show_spinner=False)
def fetch_news(query: str, ticker: str = "") -> dict:
    raw_titles = []

    # Primary: Yahoo Finance built-in news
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
            url = f"https://www.bing.com/news/search?q={q}&format=rss"
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                timeout=8,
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
        "headline": headlines[0] if headlines else "No recent headlines",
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
            threads=True,
        )
    except Exception:
        return pd.DataFrame()


def extract_ticker_df(raw_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    try:
        if isinstance(raw_df.columns, pd.MultiIndex):
            if ticker in raw_df.columns.get_level_values(0):
                df = raw_df[ticker].copy()
            elif ticker in raw_df.columns.get_level_values(-1):
                df = raw_df.xs(ticker, axis=1, level=-1).copy()
            else:
                return pd.DataFrame()
        else:
            df = raw_df.copy()

        df = df.dropna(how="all")
        if df.empty:
            return pd.DataFrame()
        return df
    except Exception:
        return pd.DataFrame()
