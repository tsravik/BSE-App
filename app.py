import time, re, html, urllib.parse, datetime, pytz, requests
import pandas as pd, numpy as np, yfinance as yf, streamlit as st
import xml.etree.ElementTree as ET

st.set_page_config(page_title="BSE Intraday Top 3", page_icon="📈", layout="centered")

BSE_WATCHLIST = [
    "RELIANCE.BO", "TCS.BO", "HDFCBANK.BO", "ICICIBANK.BO", "BHARTIARTL.BO",
    "SBIN.BO", "INFY.BO", "LICI.BO", "ITC.BO", "HINDUNILVR.BO",
    "LT.BO", "BAJFINANCE.BO", "HCLTECH.BO", "MARUTI.BO", "SUNPHARMA.BO",
    "ADANIPORTS.BO", "KOTAKBANK.BO", "TITAN.BO", "ONGC.BO", "TATAMOTORS.BO",
    "NTPC.BO", "AXISBANK.BO", "ULTRACEMCO.BO", "M&M.BO", "ASIANPAINT.BO",
    "POWERGRID.BO", "BAJAJFINSV.BO", "WIPRO.BO", "NESTLEIND.BO", "TATASTEEL.BO"
]

POS = {"surge", "gain", "profit", "beat", "growth", "win", "order", "upgrade", "bullish", "rally", "dividend", "approval", "rise", "high", "strong", "buy", "boost", "record"}
NEG = {"drop", "loss", "fall", "miss", "downgrade", "bearish", "probe", "fine", "penalty", "lawsuit", "delay", "slump", "cut", "debt", "fraud", "resign", "weak", "sell", "crash", "warning"}

def sanitize_text(text: str) -> str:
    clean = re.sub(r" - [^-]+$", "", html.unescape(text))
    clean = re.sub(r"[^a-zA-Z0-9\s\.\-%]", " ", re.sub(r"http\S+", "", clean))
    return re.sub(r"\s+", " ", clean).strip()

def fetch_news(query: str) -> dict:
    url = f"https://google.com{urllib.parse.quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        root = ET.fromstring(requests.get(url, timeout=8).content)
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
        return {"score": score, "headline": headlines[0] if headlines else "No recent headlines"}
    except Exception:
        return {"score": 0, "headline": "News feed unavailable"}

def get_candles(ticker: str) -> pd.DataFrame:
    try:
        df = yf.download(ticker, period="5d", interval="5m", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df.dropna()
    except Exception:
        return pd.DataFrame()

def get_market_mood() -> dict:
    df = get_candles("^BSESN")
    news = fetch_news("BSE Sensex Indian stock market today")
    if len(df) < 25:
        return {"mood": "NEUTRAL", "price": 0.0, "pct": 0.0, "headline": news["headline"]}
    close = df["Close"]
    ema9, ema21 = close.ewm(span=9, adjust=False).mean(), close.ewm(span=21, adjust=False).mean()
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
    return {"mood": mood, "price": round(price, 2), "pct": round(pct, 2), "headline": news["headline"]}

def analyze_stock(ticker: str, market_mood: str):
    df = get_candles(ticker)
    if len(df) < 35:
        return None
    close, vol = df["Close"], df["Volume"]
    ema9, ema21 = close.ewm(span=9, adjust=False).mean(), close.ewm(span=21, adjust=False).mean()
    tp_vol = ((df["High"] + df["Low"] + close) / 3.0) * vol
    cum_vol = vol.groupby(df.index.date).cumsum()
    vwap = np.where(cum_vol > 0, tp_vol.groupby(df.index.date).cumsum() / cum_vol, close)
    delta = close.diff()
    rs = delta.clip(lower=0).rolling(14).mean() / (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])
    rsi = 50.0 if np.isnan(rsi) else rsi
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    avg_vol = float(vol.iloc[-21:-1].mean())
    vol_ratio = float(vol.iloc[-1]) / avg_vol if avg_vol > 0 else 1.0
    px, vw = float(close.iloc[-1]), float(vwap[-1])
    m_bull = float(macd.iloc[-1]) > float(sig.iloc[-1])

    bull = (2.0 if px > vw else 0) + (2.0 if float(ema9.iloc[-1]) > float(ema21.iloc[-1]) else 0) + (1.5 if m_bull else 0) + (1.5 if 52 <= rsi <= 72 else 0) + (min(vol_ratio, 2.5) if vol_ratio >= 1.2 else 0)
    bear = (2.0 if px < vw else 0) + (2.0 if float(ema9.iloc[-1]) < float(ema21.iloc[-1]) else 0) + (1.5 if not m_bull else 0) + (1.5 if 28 <= rsi <= 48 else 0) + (min(vol_ratio, 2.5) if vol_ratio >= 1.2 else 0)

    if bull >= 5.5 and bull > bear:
        signal, score = "BUY SETUP", bull
    elif bear >= 5.5 and bear > bull:
        signal, score = "SELL SETUP", bear
    else:
        return None

    name = ticker.replace(".BO", "")
    news = fetch_news(f"{name} share price BSE India")
    if ("BUY" in signal and news["score"] <= -2) or ("SELL" in signal and news["score"] >= 2):
        return None
    bonus = 1.0 if (("BUY" in signal and market_mood == "BULLISH") or ("SELL" in signal and market_mood == "BEARISH")) else 0.0
    priority = round(score + bonus + abs(news["score"]) * 0.4, 2)
    return {"ticker": name, "signal": signal, "price": round(px, 2), "vwap": round(vw, 2), "rsi": round(rsi, 1), "macd": "Bullish" if m_bull else "Bearish", "vol": round(vol_ratio, 2), "headline": news["headline"], "score": priority}

st.title("📈 BSE Intraday Top 3")
st.caption("Cloud Technical Chart & Sanitized News Scanner (Works with PC Off)")
c1, c2 = st.columns(2)
c1.button("🔄 Scan Now", use_container_width=True, type="primary")
auto_refresh = c2.toggle("Auto-Refresh (10m)", value=False)
st.write(f"**Last Checked:** {datetime.datetime.now(pytz.timezone('Asia/Kolkata')).strftime('%I:%M:%S %p IST')}")

with st.spinner("Scanning BSE Sensex, technical charts & news..."):
    market = get_market_mood()
    m1, m2 = st.columns(2)
    m1.metric("BSE Sensex", f"{market['price']:,.0f}", f"{market['pct']}%")
    m2.metric("Market Mood", market["mood"])
    st.info(f"**Top Market Headline:** {market['headline']}")
    bar = st.progress(0)
    results = []
    for idx, t in enumerate(BSE_WATCHLIST):
        bar.progress((idx + 1) / len(BSE_WATCHLIST))
        item = analyze_stock(t, market["mood"])
        if item:
            results.append(item)
    bar.empty()
    top_3 = sorted(results, key=lambda x: x["score"], reverse=True)[:3]
    st.subheader("🎯 Top 3 Priority Watchlist")
    if not top_3:
        st.warning("No high-conviction setups found right now. Tap Scan Now in 10 minutes.")
    for rank, s in enumerate(top_3, 1):
        badge = "🟢" if "BUY" in s["signal"] else "🔴"
        with st.container(border=True):
            st.markdown(f"### #{rank} {s['ticker']} — {badge} {s['signal']}")
            k1, k2, k3 = st.columns(3)
            k1.metric("Price", f"₹{s['price']}")
            k2.metric("VWAP", f"₹{s['vwap']}")
            k3.metric("RSI (14)", f"{s['rsi']}")
            st.caption(f"**MACD:** {s['macd']} | **Volume:** {s['vol']}x | **Score:** {s['score']}")
            st.write(f"📰 *{s['headline']}*")

st.caption("Disclaimer: Delayed Yahoo Finance data for educational research only, not financial advice.")
if auto_refresh:
    time.sleep(600)
    st.rerun()
