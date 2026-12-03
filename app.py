import datetime
import html
import json
from pathlib import Path
import re
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytz
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="BSE Intraday Buy Tracker", page_icon="📈", layout="wide")

IST = pytz.timezone("Asia/Kolkata")
STATE_FILE = Path(__file__).resolve().parent / "daily_signals.json"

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


def get_now_ist() -> datetime.datetime:
    return datetime.datetime.now(IST)


def get_today_ist() -> str:
    return get_now_ist().strftime("%Y-%m-%d")


def is_bse_open(now_ist: datetime.datetime) -> bool:
    if now_ist.weekday() >= 5:
        return False
    t = now_ist.time()
    return datetime.time(9, 15) <= t <= datetime.time(15, 30)


def save_daily_signals(today_str: str, signals: dict) -> None:
    payload = {"date": today_str, "signals": signals}
    st.session_state["daily_tracker"] = payload
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except Exception:
        pass


def load_daily_signals(today_str: str) -> dict:
    if "daily_tracker" in st.session_state:
        if st.session_state["daily_tracker"].get("date") == today_str:
            return st.session_state["daily_tracker"].get("signals", {})
        st.session_state["daily_tracker"] = {"date": today_str, "signals": {}}

    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("date") == today_str:
                st.session_state["daily_tracker"] = data
                return data.get("signals", {})
        except Exception:
            pass

    fresh = {"date": today_str, "signals": {}}
    st.session_state["daily_tracker"] = fresh
    save_daily_signals(today_str, {})
    return {}


def sanitize_text(text: str) -> str:
    clean = re.sub(r"\s+-\s+[^-]+$", "", html.unescape(text))
    clean = re.sub(r"http\S+", "", clean)
    clean = re.sub(r"[^a-zA-Z0-9\s\.\-%&]", " ", clean)
    return re.sub(r"\s+", " ", clean).strip()


def make_headline_link(url: str, title: str) -> str:
    clean_title = sanitize_text(title) or "Open news"
    if not url:
        return ""
    encoded_title = urllib.parse.quote(clean_title, safe="")
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}st_headline={encoded_title}"


@st.cache_data(ttl=180, show_spinner=False)
def fetch_news(query: str, ticker: str = "") -> dict:
    raw_entries: list[tuple[str, str]] = []

    if ticker:
        try:
            news_items = yf.Ticker(ticker).news or []
            for item in news_items[:8]:
                if isinstance(item, dict):
                    content = item.get("content") if isinstance(item.get("content"), dict) else {}
                    t = item.get("title") or content.get("title") or ""
                    canonical = content.get("canonicalUrl") if isinstance(content.get("canonicalUrl"), dict) else {}
                    click_through = content.get("clickThroughUrl") if isinstance(content.get("clickThroughUrl"), dict) else {}
                    link = (
                        item.get("link")
                        or canonical.get("url")
                        or click_through.get("url")
                        or ""
                    )
                    if t:
                        raw_entries.append((t, link))
        except Exception:
            pass

    if not raw_entries and query:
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
                link_el = item.find("link")
                if t is not None and t.text:
                    link_val = link_el.text.strip() if (link_el is not None and link_el.text) else ""
                    if "bing.com/news/apiclick" in link_val and "url=" in link_val:
                        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(link_val).query)
                        if "url" in parsed and parsed["url"]:
                            link_val = parsed["url"][0]
                    raw_entries.append((t.text, link_val))
        except Exception:
            pass

    seen, headlines, score = set(), [], 0
    for title_text, link_url in raw_entries:
        clean = sanitize_text(title_text)
        low = clean.lower()
        if low in seen or len(clean) < 10:
            continue
        seen.add(low)
        fallback_search = f"https://www.bing.com/news/search?q={urllib.parse.quote_plus(clean)}"
        final_url = link_url if link_url.startswith("http") else fallback_search
        headlines.append((clean, final_url))
        words = set(re.findall(r"[a-z]+", low))
        score += len(words & POS) - len(words & NEG)

    if headlines:
        top_title, top_url = headlines[0]
        return {
            "score": score,
            "headline_title": top_title,
            "headline_link": make_headline_link(top_url, top_title),
        }

    fallback_q = urllib.parse.quote_plus(query or ticker)
    return {
        "score": 0,
        "headline_title": "Search latest news",
        "headline_link": make_headline_link(f"https://www.bing.com/news/search?q={fallback_q}", "Search latest news"),
    }


@st.cache_data(ttl=60, show_spinner=False)
def fetch_all_candles(tickers: tuple[str, ...]) -> pd.DataFrame:
    try:
        df = yf.download(
            list(tickers),
            period="5d",
            interval="5m",
            group_by="ticker",
            progress=False,
            threads=True,
        )
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _normalize_ist_index(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC").tz_convert(IST)
    else:
        out.index = out.index.tz_convert(IST)
    return out.sort_index()


def extract_ticker_df(raw_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    try:
        candidates = [ticker, ticker.replace("&", "%26")]
        df = pd.DataFrame()

        if isinstance(raw_df.columns, pd.MultiIndex):
            lvl0 = raw_df.columns.get_level_values(0)
            lvl1 = raw_df.columns.get_level_values(-1)
            for cand in candidates:
                if cand in lvl0:
                    df = raw_df[cand].copy()
                    break
                if cand in lvl1:
                    df = raw_df.xs(cand, axis=1, level=-1).copy()
                    break
        else:
            df = raw_df.copy()

        if df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna(how="all")
        if df.empty:
            return pd.DataFrame()

        return _normalize_ist_index(df)
    except Exception:
        return pd.DataFrame()


def compute_levels(session_df: pd.DataFrame, ltp: float, vwap: float, rr_ratio: float) -> tuple[float, float, float]:
    entry = round(ltp, 2)
    recent_low = float(session_df["
