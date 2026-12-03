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

st.set_page_config(page_title="BSE Intraday Buy Top 10", page_icon="📈", layout="centered")

IST = pytz.timezone("Asia/Kolkata")

# Deduplicated BSE Watchlist (including post-demerger Tata Motors tickers TMCV.BO & TMPV.BO)
BSE_WATCHLIST = list(dict.fromkeys([
    "RELIANCE.BO", "TCS.BO", "HDFCBANK.BO", "ICICIBANK.BO", "BHARTIARTL.BO",
    "SBIN.BO", "INFY.BO", "LICI.BO", "ITC.BO", "HINDUNILVR.BO",
    "LT.BO", "BAJFINANCE.BO", "HCLTECH.BO", "MARUTI.BO", "SUNPHARMA.BO",
    "ADANIPORTS.BO", "KOTAKBANK.BO", "TITAN.BO", "ONGC.BO", "TMCV.BO",
    "TMPV.BO", "AXISBANK.BO", "NTPC.BO", "ULTRACEMCO.BO", "M&M.BO",
    "ASIANPAINT.BO", "POWERGRID.BO", "BAJAJFINSV.BO", "WIPRO.BO",
    "NESTLEIND.BO", "TATASTEEL.BO"
]))

# Optional friendly names for cleaner Google News search queries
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


def sanitize_text(text: str) -> str:
    clean = re.sub(r" - [^-]+$", "", html.unescape(text))
    clean = re.sub(r"[^a-zA-Z0-9\s\.\-%]", " ", re.sub(r"http\S+", "", clean))
    return re.sub(r"\s+", " ", clean).strip()


@st.cache_data(ttl=120, show_spinner=False)
def fetch_news(query: str) -> dict:
    url = f"https://google.com{urllib.parse.quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    headers = {"User-Agent": "Mozilla/5.0"}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=8)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        seen, headlines, score = set(), [], 0
        for item in root.findall(".//item")[:8]:
            title = item.find("title")
            if title is None or not title.text:
                continue
            clean = sanitize_text(title.text)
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
    except Exception:
        return {"score": 0, "headline": "News feed unavailable"}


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

        # Ensure index is converted to IST so intraday resets align with Indian market hours
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df.index = df.index.tz_convert(IST)
        return df
    except Exception:
        return pd.DataFrame()


def get_market_mood(raw_df: pd.DataFrame) -> dict:
    df = extract_ticker_df(raw_df, "^BSESN")
    news = fetch_news("BSE Sensex Indian stock market today")
    if len(df) < 25:
        return {"mood": "NEUTRAL", "price": 0.0, "pct": 0.0, "headline": news["headline"]}

    close = df["Close"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    price = float(close.iloc[-1])

    today_df = df[df.index.date == df.index[-1].date()]
    day_open = float(today_df["Open"].iloc[0]) if not today_df.empty else float(close.iloc[-20])
    pct = ((price - day_open) / day_open) * 100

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
    if len(df) < 35:
        return None

    high, low, close, vol = df["High"], df["Low"], df["Close"], df["Volume"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()

    # Intraday IST-aligned VWAP
    tp_vol = ((high + low + close) / 3.0) * vol
    cum_vol = vol.groupby(df.index.date).cumsum()
    vwap = pd.Series(
        np.where(cum_vol > 0, tp_vol.groupby(df.index.date).cumsum() / cum_vol, close),
        index=df.index
    )

    delta = close.diff()
    rs = (
        delta.clip(lower=0).rolling(14).mean()
        / (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    )
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])
    rsi = 50.0 if np.isnan(rsi) else rsi

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1
    ).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    px = float(close.iloc[-1])
    atr = px * 0.005 if (np.isnan(atr) or atr <= 0) else atr

    # Evaluate volume on the most recently completed 5-min candle (iloc[-2])
    avg_vol = float(vol.iloc[-22:-2].mean())
    vol_ratio = float(vol.iloc[-2]) / avg_vol if avg_vol > 0 else 1.0

    vw = float(vwap.iloc[-1])
    e9, e21 = float(ema9.iloc[-1]), float(ema21.iloc[-1])
    m_bull = float(macd.iloc[-1]) > float(sig.iloc[-1])

    bull = 0.0
    reasons = []

    if px > vw:
        bull += 2.0
        reasons.append(f"Trading above intraday VWAP (₹{vw:.2f}), showing strong buyer support.")
    if e9 > e21:
        bull += 2.0
        reasons.append("Bullish EMA trend (9-EMA is above 21-EMA) confirming upward direction.")
    if m_bull:
        bull += 1.5
        reasons.append("MACD line crossed above the signal line, signaling fresh upward momentum.")
    if 52 <= rsi <= 72:
        bull += 1.5
        reasons.append(f"RSI is at {rsi:.1f}, sitting in a healthy bullish zone without being overbought.")
    if vol_ratio >= 1.2:
        bull += min(vol_ratio, 2.5)
        reasons.append(f"Last completed candle volume surged {vol_ratio:.1f}x above average, confirming buyer interest.")

    if bull < 5.0:
        return None

    symbol = ticker.replace(".BO", "")
    search_name = NEWS_NAME_MAP.get(symbol, symbol)
    news = fetch_news(f"{search_name} share price BSE India")
    if news["score"] <= -2:
        return None

    if news["score"] > 0:
        reasons.append(f"Supported by positive news sentiment (+{news['score']}) from recent headlines.")
    if market_mood == "BULLISH":
        reasons.append("Aligned with a broader bullish BSE Sensex intraday trend.")

    entry_px = round(px, 2)
    target_exit = round(px + (2.0 * atr), 2)
    stop_loss = round(px - (1.2 * atr), 2)
    bonus = 1.0 if market_mood == "BULLISH" else 0.0
    priority = round(bull + bonus + max(news["score"], 0) * 0.4, 2)

    return {
        "ticker": symbol,
        "entry": entry_px,
        "exit": target_exit,
        "sl": stop_loss,
        "vwap": round(vw, 2),
        "rsi": round(rsi, 1),
        "macd": "Bullish" if m_bull else "Bearish",
        "vol": round(vol_ratio, 2),
        "headline": news["headline"],
        "reasons": reasons,
        "score": priority
    }


st.title("📈 BSE Intraday Buy Top 10")
st.caption("Buy Setups Only • Technical Entry/Exit Levels • Plain-English Buy Reasons")

c1, c2 = st.columns(2)
if c1.button("🔄 Scan Now", use_container_width=True, type="primary"):
    st.cache_data.clear()

auto_refresh = c2.toggle("Auto-Refresh (10m)", value=False)


@st.fragment(run_every=600 if auto_refresh else None)
def render_scanner():
    st.write(f"**Last Checked:** {datetime.datetime.now(IST).strftime('%I:%M:%S %p IST')}")

    with st.spinner("Batch downloading BSE data & scanning for Top 10 Buy setups..."):
        all_tickers = tuple(["^BSESN"] + BSE_WATCHLIST)
        raw_data = fetch_all_candles(all_tickers)

        market = get_market_mood(raw_data)
        m1, m2 = st.columns(2)
        m1.metric("BSE Sensex", f"{market['price']:,.0f}", f"{market['pct']}%")
        m2.metric("Market Mood", market["mood"])
        st.info(f"**Top Market Headline:** {market['headline']}")

        bar = st.progress(0)
        results = []
        for idx, t in enumerate(BSE_WATCHLIST):
            bar.progress((idx + 1) / len(BSE_WATCHLIST))
            item = analyze_stock_buy_only(t, raw_data, market["mood"])
            if item:
                results.append(item)
        bar.empty()

        top_10 = sorted(results, key=lambda x: x["score"], reverse=True)[:10]
                top_10 = sorted(results, key=lambda x: x["score"], reverse=True)[:10]
        st.subheader(f"🎯 Top {len(top_10)} Buy Watchlist Setups")

        if not top_10:
            st.warning("No strong bullish setups found right now. Tap Scan Now in 10 minutes.")

        for rank, s in enumerate(top_10, 1):
            with st.container(border=True):
                st.markdown(f"### #{rank} {s['ticker']} — 🟢 BUY SETUP (Score: {s['score']})")
                p1, p2, p3 = st.columns(3)
                p1.metric("Entry Price", f"₹{s['entry']}")
                p2.metric("Target Exit", f"₹{s['exit']}")
                p3.metric("Stop-Loss", f"₹{s['sl']}")
                st.caption(f"**VWAP:** ₹{s['vwap']} | **RSI:** {s['rsi']} | **MACD:** {s['macd']} | **Vol:** {s['vol']}x")
                st.markdown("**Why this setup triggered:**")
                for r in s["reasons"]:
                    st.markdown(f"- {r}")
                st.write(f"📰 *{s['headline']}*")


render_scanner()
st.caption("Disclaimer: Delayed Yahoo Finance data & ATR reference levels for educational research only, not financial advice.")

