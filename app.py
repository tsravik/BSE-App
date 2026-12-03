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
    recent_low = float(session_df["Low"].tail(5).min())
    raw_support = min(recent_low, vwap) if vwap > 0 else recent_low
    if raw_support >= entry:
        raw_support = entry * 0.995
    stop_loss = round(raw_support * 0.9975, 2)
    min_risk = max(entry * 0.0035, 0.05)
    risk = max(entry - stop_loss, min_risk)
    stop_loss = round(entry - risk, 2)
    target = round(entry + (risk * rr_ratio), 2)
    return entry, stop_loss, target


def format_pnl_vs_target(ltp: float, target_price: float | None) -> str:
    if target_price is None or np.isnan(ltp) or np.isnan(target_price) or target_price <= 0:
        return "—"
    pnl_rs = ltp - target_price
    pnl_pct = (pnl_rs / target_price) * 100.0
    return f"{pnl_rs:+.2f} ({pnl_pct:+.2f}%)"


def headline_column_config() -> dict:
    return {
        "Headline": st.column_config.LinkColumn(
            "Headline",
            help="Click to open the news article in a new tab",
            display_text=r"[?&]st_headline=([^&]+)",
        )
    }


def analyze_intraday_ticker(
    ticker: str,
    df: pd.DataFrame,
    today_str: str,
    min_vol_ratio: float,
    min_sentiment: int,
    rr_ratio: float,
    locked_info: dict | None,
) -> dict:
    sym = ticker.replace(".BO", "")
    company = NEWS_NAME_MAP.get(sym, sym)
    news = fetch_news(f"{company} stock BSE share", ticker=ticker)

    required = {"Open", "High", "Low", "Close"}
    if df.empty or not required.issubset(set(df.columns)):
        return {
            "Symbol": sym,
            "LTP": np.nan,
            "Entry": np.nan,
            "Stop Loss": np.nan,
            "Target (Exit)": np.nan,
            "P&L vs Target": "—",
            "Change %": np.nan,
            "EMA9/21": "N/A",
            "News Score": int(news["score"]),
            "Signal": "NO DATA",
            "Headline": news["headline_link"],
        }

    work = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if work.empty:
        return {
            "Symbol": sym,
            "LTP": np.nan,
            "Entry": np.nan,
            "Stop Loss": np.nan,
            "Target (Exit)": np.nan,
            "P&L vs Target": "—",
            "Change %": np.nan,
            "EMA9/21": "N/A",
            "News Score": int(news["score"]),
            "Signal": "NO DATA",
            "Headline": news["headline_link"],
        }

    today_mask = work.index.strftime("%Y-%m-%d") == today_str
    session_df = work.loc[today_mask].copy()
    if session_df.empty:
        last_date = work.index[-1].strftime("%Y-%m-%d")
        session_df = work.loc[work.index.strftime("%Y-%m-%d") == last_date].copy()

    market_only = session_df.between_time("09:15", "15:30")
    if not market_only.empty:
        session_df = market_only

    has_vol = "Volume" in session_df.columns and session_df["Volume"].fillna(0).sum() > 0
    if has_vol:
        vol = session_df["Volume"].fillna(0).astype(float)
        tp = (session_df["High"] + session_df["Low"] + session_df["Close"]) / 3.0
        cum_vol = vol.replace(0, np.nan).cumsum()
        vwap_series = (tp * vol).cumsum() / cum_vol
        vwap = float(vwap_series.iloc[-1]) if pd.notna(vwap_series.iloc[-1]) else float(session_df["Close"].iloc[-1])
        avg_vol = float(vol.iloc[:-1].tail(20).mean()) if len(vol) > 1 else float(vol.iloc[-1])
        last_vol = float(vol.iloc[-1])
        vol_ratio = round(last_vol / avg_vol, 2) if avg_vol > 0 else 1.0
    else:
        vwap = float(((session_df["High"] + session_df["Low"] + session_df["Close"]) / 3.0).mean())
        vol_ratio = np.nan

    close_series = session_df["Close"].astype(float)
    ema9 = close_series.ewm(span=9, adjust=False).mean().iloc[-1]
    ema21 = close_series.ewm(span=21, adjust=False).mean().iloc[-1]
    ltp = float(close_series.iloc[-1])

    session_open = float(session_df["Open"].iloc[0])
    pct_change = round(((ltp - session_open) / session_open) * 100.0, 2) if session_open > 0 else 0.0

    entry, stop_loss, target = compute_levels(session_df, ltp, vwap, rr_ratio)
    news_score = int(news["score"])

    above_vwap = ltp > vwap
    ema_bullish = ema9 > ema21
    vol_ok = True if np.isnan(vol_ratio) else (vol_ratio >= min_vol_ratio)
    news_ok = news_score >= min_sentiment

    if above_vwap and ema_bullish and vol_ok and news_ok:
        signal = "BUY"
    elif above_vwap and ema_bullish:
        signal = "WATCH"
    else:
        signal = "HOLD"

    active_target = target
    if locked_info and locked_info.get("target") is not None:
        active_target = float(locked_info["target"])

    pnl_str = format_pnl_vs_target(round(ltp, 2), active_target)

    return {
        "Symbol": sym,
        "LTP": round(ltp, 2),
        "Entry": entry,
        "Stop Loss": stop_loss,
        "Target (Exit)": round(active_target, 2),
        "P&L vs Target": pnl_str,
        "Change %": pct_change,
        "EMA9/21": "Bullish" if ema_bullish else "Bearish",
        "News Score": news_score,
        "Signal": signal,
        "Headline": news["headline_link"],
    }


def main() -> None:
    now_ist = get_now_ist()
    today_str = get_today_ist()
    locked_signals = load_daily_signals(today_str)

    st.title("📈 BSE Intraday Buy Tracker")
    st.caption(
        f"IST Time: {now_ist.strftime('%Y-%m-%d %H:%M:%S')} | "
        f"Session: {'OPEN' if is_bse_open(now_ist) else 'CLOSED / OFF-HOURS'}"
    )

    with st.sidebar:
        st.header("Signal & Risk Settings")
        min_vol_ratio = st.slider("Min Volume Ratio vs 20-bar Avg", 0.5, 3.0, 1.1, 0.1)
        min_sentiment = st.slider("Min News Score", -3, 5, 0, 1)
        rr_ratio = st.slider("Target Risk-Reward Ratio (1 : R)", 1.0, 3.5, 2.0, 0.25)
        lock_buys = st.checkbox("Lock BUY signals for today", value=True)
        col_a, col_b = st.columns(2)
        if col_a.button("Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        if col_b.button("Reset Today's Lock", use_container_width=True):
            save_daily_signals(today_str, {})
            st.rerun()

    with st.spinner("Fetching 5m BSE candles and news..."):
        raw_df = fetch_all_candles(ALL_TICKERS)

    sensex_df = extract_ticker_df(raw_df, "^BSESN")
    if not sensex_df.empty and "Close" in sensex_df.columns:
        s_close = sensex_df["Close"].dropna()
        s_open = sensex_df["Open"].dropna()
        if not s_close.empty and not s_open.empty:
            s_ltp = float(s_close.iloc[-1])
            s_diff = s_ltp - float(s_open.iloc[0])
            s_pct = (s_diff / float(s_open.iloc[0])) * 100.0
            st.metric("SENSEX (^BSESN)", f"{s_ltp:,.2f}", f"{s_diff:+,.2f} ({s_pct:+.2f}%)")

    rows = []
    new_locks = dict(locked_signals)

    for ticker in BSE_WATCHLIST:
        t_df = extract_ticker_df(raw_df, ticker)
        res = analyze_intraday_ticker(
            ticker,
            t_df,
            today_str,
            min_vol_ratio,
            min_sentiment,
            rr_ratio,
            locked_signals.get(ticker),
        )
        if lock_buys and res["Signal"] == "BUY" and ticker not in new_locks:
            new_locks[ticker] = {
                "locked_at": now_ist.strftime("%H:%M:%S"),
                "entry": res["Entry"],
                "stop_loss": res["Stop Loss"],
                "target": res["Target (Exit)"],
                "headline": res["Headline"],
            }
            res["P&L vs Target"] = format_pnl_vs_target(res["LTP"], res["Target (Exit)"])
        rows.append(res)

    if lock_buys and new_locks != locked_signals:
        save_daily_signals(today_str, new_locks)
        locked_signals = new_locks

    results_df = pd.DataFrame(rows)
    ltp_by_sym = dict(zip(results_df["Symbol"], results_df["LTP"]))
    link_cfg = headline_column_config()

    st.subheader("Active BUY Signals (Entry / Stop Loss / Target)")
    buys_df = results_df[results_df["Signal"] == "BUY"]
    if buys_df.empty:
        st.info("No stocks currently meet all BUY criteria. Entry, SL, and Target levels are still visible in the Full Watchlist below.")
    else:
        st.dataframe(
            buys_df[[
                "Symbol", "LTP", "Entry", "Stop Loss", "Target (Exit)",
                "P&L vs Target", "Change %", "News Score", "Headline"
            ]],
            column_config=link_cfg,
            use_container_width=True,
            hide_index=True,
        )

    st.subheader(f"Locked BUY Picks ({today_str})")
    if not locked_signals:
        st.caption("No BUY signals locked yet today.")
    else:
        locked_rows = []
        for k, v in locked_signals.items():
            sym = k.replace(".BO", "")
            target_px = v.get("target")
            curr_ltp = ltp_by_sym.get(sym, np.nan)
            pnl_val = format_pnl_vs_target(curr_ltp, float(target_px)) if target_px is not None else "—"
            saved_headline = v.get("headline", "")
            if saved_headline and not str(saved_headline).startswith("http"):
                saved_headline = make_headline_link(
                    f"https://www.bing.com/news/search?q={urllib.parse.quote_plus(str(saved_headline))}",
                    str(saved_headline),
                )
            locked_rows.append({
                "Symbol": sym,
                "Locked At (IST)": v.get("locked_at", ""),
                "Entry": v.get("entry", ""),
                "Current LTP": curr_ltp,
                "Stop Loss": v.get("stop_loss", ""),
                "Target (Exit)": target_px,
                "P&L vs Target": pnl_val,
                "Headline": saved_headline,
            })
        st.dataframe(
            pd.DataFrame(locked_rows),
            column_config=link_cfg,
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Full BSE Watchlist")
    st.dataframe(
        results_df[[
            "Symbol", "LTP", "Entry", "Stop Loss", "Target (Exit)",
            "P&L vs Target", "Change %", "EMA9/21", "News Score", "Signal", "Headline"
        ]],
        column_config=link_cfg,
        use_container_width=True,
        hide_index=True,
    )


if __name__ == "__main__":
    main()
