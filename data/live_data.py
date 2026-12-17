import yfinance as yf
import pandas as pd
from datetime import datetime


def fetch_live_price(ticker: str) -> dict:
    try:
        stock = yf.Ticker(ticker)
        info = stock.fast_info
        hist = stock.history(period="2d")

        price = round(float(info.last_price), 2)
        prev_close = round(float(hist["Close"].iloc[-2]), 2) if len(hist) >= 2 else price
        change_abs = round(price - prev_close, 2)
        change_pct = round((change_abs / prev_close) * 100, 2) if prev_close else 0

        return {
            "ticker": ticker.upper(),
            "price": price,
            "change_abs": change_abs,
            "change_pct": change_pct,
            "volume": int(info.last_volume),
            "market_cap_B": round(float(info.market_cap) / 1e9, 1) if info.market_cap else None,
            "52w_high": round(float(info.fifty_two_week_high), 2),
            "52w_low": round(float(info.fifty_two_week_low), 2),
            "timestamp": datetime.utcnow().isoformat(),
            "source": "yfinance_live",
        }
    except Exception:
        return None


def fetch_historical(ticker: str, period_days: int = 30) -> dict:
    try:
        stock = yf.Ticker(ticker)
        period = f"{period_days}d" if period_days <= 59 else f"{period_days // 30}mo"
        hist = stock.history(period=period)

        records = []
        for date, row in hist.iterrows():
            records.append({
                "date": date.strftime("%Y-%m-%d"),
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]),
            })

        closes = [r["close"] for r in records]
        return {
            "ticker": ticker.upper(),
            "period_days": len(records),
            "data": records,
            "summary": {
                "start_price": closes[0],
                "end_price": closes[-1],
                "return_pct": round((closes[-1] - closes[0]) / closes[0] * 100, 2),
                "volatility_pct": round((max(closes) - min(closes)) / min(closes) * 100, 2),
                "avg_volume": int(sum(r["volume"] for r in records) / len(records)),
            },
            "source": "yfinance_live",
        }
    except Exception:
        return None
