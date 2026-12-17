import random
import statistics
from datetime import datetime
from fastmcp import FastMCP

mcp = FastMCP(name="FraudSignalServer")


def _z_score(value: float, mean: float, std: float) -> float:
    if std == 0:
        return 0.0
    return round(abs((value - mean) / std), 3)


@mcp.tool(description="Analyze a financial transaction for fraud signals and anomaly scores")
def analyze_transaction(
    amount: float,
    ticker: str,
    transaction_type: str,
    account_age_days: int = 365,
    avg_transaction_amount: float = 5000.0,
) -> dict:
    signals = []
    scores = []

    ratio = amount / max(avg_transaction_amount, 1)
    if ratio > 10:
        signals.append(f"Transaction {ratio:.1f}x above account average")
        scores.append(85)
    elif ratio > 5:
        signals.append(f"Transaction {ratio:.1f}x above account average")
        scores.append(55)
    else:
        scores.append(10)

    if account_age_days < 30 and amount > 10000:
        signals.append("New account executing large transaction")
        scores.append(75)

    if amount % 1000 == 0 and amount >= 5000:
        signals.append(f"Round number ${amount:,.0f} — possible structuring")
        scores.append(40)

    type_risk = {"WIRE": 35, "TRANSFER": 25, "SELL": 15, "BUY": 10}
    scores.append(type_risk.get(transaction_type.upper(), 20))

    final_score = round(
        min(statistics.mean(scores) + (max(scores) - statistics.mean(scores)) * 0.4, 100), 1
    )

    if final_score >= 70:
        risk_level = "HIGH"
        recommendation = "BLOCK — Escalate to compliance team immediately"
    elif final_score >= 40:
        risk_level = "MEDIUM"
        recommendation = "REVIEW — Require additional authentication"
    else:
        risk_level = "LOW"
        recommendation = "APPROVE — Standard processing"

    return {
        "transaction_id": f"TXN-{random.randint(100000, 999999)}",
        "ticker": ticker.upper(),
        "amount_usd": amount,
        "transaction_type": transaction_type.upper(),
        "fraud_score": final_score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "signals_detected": signals if signals else ["No significant anomalies detected"],
        "z_score": _z_score(amount, avg_transaction_amount, avg_transaction_amount * 0.5),
        "analyzed_at": datetime.utcnow().isoformat(),
    }


@mcp.tool(description="Detect market manipulation patterns in trading data")
def detect_market_manipulation(
    ticker: str, price_change_pct: float, volume_surge_pct: float
) -> dict:
    ticker = ticker.upper()
    patterns = []
    risk_score = 0

    if price_change_pct > 15 and volume_surge_pct > 200:
        patterns.append("PUMP_AND_DUMP: Abnormal price spike with massive volume surge")
        risk_score += 80

    if volume_surge_pct > 300 and abs(price_change_pct) < 2:
        patterns.append("WASH_TRADING: Extreme volume with minimal price movement")
        risk_score += 70

    if volume_surge_pct > 150 and abs(price_change_pct) > 5:
        patterns.append("SPOOFING_INDICATOR: Suspicious volume-price divergence")
        risk_score += 50

    risk_score = min(risk_score, 100)

    return {
        "ticker": ticker,
        "price_change_pct": price_change_pct,
        "volume_surge_pct": volume_surge_pct,
        "manipulation_score": risk_score,
        "risk_level": "HIGH" if risk_score > 60 else "MEDIUM" if risk_score > 30 else "LOW",
        "patterns_detected": patterns if patterns else ["No manipulation patterns detected"],
        "regulatory_flag": risk_score > 60,
        "sec_referral_recommended": risk_score > 80,
        "analyzed_at": datetime.utcnow().isoformat(),
    }


@mcp.tool(description="Run batch fraud screening across multiple accounts")
def batch_screen_accounts(account_ids: list[str]) -> dict:
    account_ids = account_ids[:20]

    results = [
        {
            "account_id": aid,
            "risk_score": (score := random.randint(5, 95)),
            "risk_level": "HIGH" if score > 70 else "MEDIUM" if score > 40 else "LOW",
            "last_flagged_days_ago": random.randint(0, 180) if score > 50 else None,
            "suspicious_transactions": random.randint(0, 5) if score > 50 else 0,
        }
        for aid in account_ids
    ]

    flagged = [r for r in results if r["risk_level"] == "HIGH"]

    return {
        "total_accounts_screened": len(results),
        "high_risk_count": len(flagged),
        "medium_risk_count": len([r for r in results if r["risk_level"] == "MEDIUM"]),
        "low_risk_count": len([r for r in results if r["risk_level"] == "LOW"]),
        "flagged_accounts": flagged,
        "all_results": results,
        "screened_at": datetime.utcnow().isoformat(),
    }


if __name__ == "__main__":
    import os
    mcp.run(transport="http", port=int(os.getenv("FRAUD_SIGNAL_PORT", 8003)))
