"""Portfolio maths on real daily returns. Pure functions; no I/O."""
import math

import numpy as np

TRADING_DAYS = 252
MIN_DAYS = 60


def aligned_returns(series: dict[str, list[dict]]) -> tuple[list[str], np.ndarray]:
    """Daily simple returns on the dates every series shares. Shape (days, tickers)."""
    maps = {t: {b["date"]: b["close"] for b in bars} for t, bars in series.items()}
    dates = sorted(set.intersection(*(set(m) for m in maps.values())))
    if len(dates) <= MIN_DAYS:
        raise ValueError(f"need more than {MIN_DAYS} shared trading days, got {len(dates)}")
    prices = np.array([[maps[t][d] for t in series] for d in dates])
    return dates[1:], prices[1:] / prices[:-1] - 1


def historical_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """One-day loss not exceeded with the given confidence, as a positive fraction."""
    return max(0.0, -float(np.quantile(returns, 1 - confidence)))


def sharpe(returns: np.ndarray, risk_free: float) -> float | None:
    vol = float(np.std(returns, ddof=1)) * math.sqrt(TRADING_DAYS)
    if vol < 1e-12:
        return None
    return (float(np.mean(returns)) * TRADING_DAYS - risk_free) / vol


def beta(returns: np.ndarray, market: np.ndarray) -> float | None:
    var = float(np.var(market, ddof=1))
    if var < 1e-18:
        return None
    return float(np.cov(returns, market, ddof=1)[0, 1]) / var


def max_drawdown(returns: np.ndarray) -> float:
    wealth = np.concatenate([[1.0], np.cumprod(1 + returns)])
    return float(np.max(1 - wealth / np.maximum.accumulate(wealth)))
