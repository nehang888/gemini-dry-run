import csv
import json
import os
from datetime import datetime, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# --- Settings ---
IST = ZoneInfo("Asia/Kolkata")
LOG_FILE = Path("trade_log.csv")
MODEL_ID = "gemini-4-hydrogen"  # Or "gemini-3.5-flash-lite" for faster/lighter calls

WATCHLIST = {
    "HDFCBANK": "HDFCBANK.NS",
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
}

RISK_PER_TRADE = 500.0
MIN_CONFIDENCE = 75
MIN_RISK_REWARD = 2.0
IS_MANUAL_TEST = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


class TradeSignal(BaseModel):
    action: Literal["BUY", "SELL", "HOLD"]
    confidence: int = Field(ge=0, le=100)
    stop_loss: float
    target: float
    reason: str


def send_telegram(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message},
            timeout=10,
        )
    except Exception as exc:
        print(f"Telegram alert failed: {exc}")


def is_market_open() -> bool:
    now = datetime.now(IST)
    if now.weekday() >= 5:
        return False
    return time(9, 20) <= now.time() <= time(15, 5)


def get_traded_today() -> set[str]:
    if not LOG_FILE.exists():
        return set()
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    traded = set()
    with LOG_FILE.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("timestamp_ist", "").startswith(today_str) and row.get("status") == "Approved":
                traded.add(row.get("symbol", ""))
    return traded


def fetch_candles(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="1mo", interval="15m", progress=False)
    if df.empty:
        raise RuntimeError(f"No candle data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    })
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + (gain / loss.replace(0, pd.NA))))
    df["vol_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
    return df.dropna()


def check_prefilter(df: pd.DataFrame) -> bool:
    if len(df) < 25:
        return False
    latest = df.iloc[-1]
    bullish = latest["close"] > latest["ema_20"] > latest["ema_50"]
    bearish = latest["close"] < latest["ema_20"] < latest["ema_50"]
    return (bullish or bearish) and (latest["vol_ratio"] >= 1.2)


def ask_gemini(snapshot: dict) -> dict:
    system_prompt = (
        "You are a strict NSE 15-minute technical analyst. "
        "Return BUY only in a clean uptrend with volume and RSI below 72; "
        "SELL only in a clean downtrend with volume and RSI above 28. "
        "Set realistic swing stop_loss and target with at least 1:2 risk-reward. "
        "Default to HOLD if structure is unclear. Keep reason under 25 words."
    )
    try:
        resp = client.models.generate_content(
            model=MODEL_ID,
            contents=f"Analyze this NSE 15m setup:\n{json.dumps(snapshot)}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=TradeSignal,
                temperature=0.0,
            ),
        )
        signal = resp.parsed or TradeSignal.model_validate_json(resp.text)
        return signal.model_dump()
    except Exception as exc:
        return {"action": "HOLD", "confidence": 0, "stop_loss": 0.0, "target": 0.0, "reason": f"Fallback: {exc}"}


def validate_trade(symbol: str, signal: dict, ltp: float, traded_today: set[str]) -> tuple[bool, int, str]:
    if symbol in traded_today:
        return False, 0, "Already traded today"
    if signal["action"] not in ("BUY", "SELL"):
        return False, 0, "Signal is HOLD"
    if signal["confidence"] < MIN_CONFIDENCE:
        return False, 0, f"Low confidence ({signal['confidence']})"

    sl, target = float(signal["stop_loss"]), float(signal["target"])
    risk = (ltp - sl) if signal["action"] == "BUY" else (sl - ltp)
    reward = (target - ltp) if signal["action"] == "BUY" else (ltp - target)

    if risk <= 0 or reward <= 0:
        return False, 0, "Invalid SL/Target direction"
    if (reward / risk) < MIN_RISK_REWARD:
        return False, 0, f"RR too low ({reward / risk:.2f})"

    qty = int(RISK_PER_TRADE // risk)
    return (True, qty, "Approved") if qty >= 1 else (False, 0, "SL wider than risk budget")


def log_row(mode: str, symbol: str, ltp: float, signal: dict, status: str, qty: int) -> None:
    exists = LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp_ist", "mode", "symbol", "ltp", "action", "confidence", "sl", "target", "qty", "status", "reason"])
        writer.writerow([
            datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
            mode, symbol, ltp, signal["action"], signal["confidence"],
            signal["stop_loss"], signal["target"], qty, status, signal["reason"],
        ])


def main() -> None:
    if not IS_MANUAL_TEST and not is_market_open():
        print("Outside NSE market hours (09:20-15:05 IST). Skipping scan.")
        return

    traded_today = get_traded_today()
    items = [next(iter(WATCHLIST.items()))] if IS_MANUAL_TEST else list(WATCHLIST.items())
    mode = "MANUAL_TEST" if IS_MANUAL_TEST else "DRY_RUN"

    for symbol, ticker in items:
        try:
            df = fetch_candles(ticker)
            if not IS_MANUAL_TEST and not check_prefilter(df):
                print(f"{symbol}: Pre-filter not triggered.")
                continue

            latest = df.iloc[-1]
            ltp = round(float(latest["close"]), 2)
            snapshot = {
                "symbol": symbol,
                "ltp": ltp,
                "ema_20": round(float(latest["ema_20"]), 2),
                "ema_50": round(float(latest["ema_50"]), 2),
                "ema_200": round(float(latest["ema_200"]), 2),
                "rsi_14": round(float(latest["rsi_14"]), 2),
                "vol_ratio": round(float(latest["vol_ratio"]), 2),
                "last_10_candles": df.tail(10)[["open", "high", "low", "close", "volume"]].round(2).to_dict("records"),
            }

            signal = ask_gemini(snapshot)
            approved, qty, status = validate_trade(symbol, signal, ltp, traded_today)
            log_row(mode, symbol, ltp, signal, status, qty)
            print(f"[{mode}] {symbol} @ {ltp} -> {signal['action']} ({status}) | {signal['reason']}")

            if approved or IS_MANUAL_TEST:
                msg = (
                    f"[{mode}] {symbol} @ ₹{ltp}\n"
                    f"Action: {signal['action']} (Conf: {signal['confidence']}%)\n"
                    f"Qty: {qty} | SL: ₹{signal['stop_loss']} | Target: ₹{signal['target']}\n"
                    f"Status: {status}\n"
                    f"Reason: {signal['reason']}"
                )
                send_telegram(msg)
        except Exception as exc:
            print(f"Error on {symbol}: {exc}")


if __name__ == "__main__":
    main()
                
