"""Transparent transaction screening rules. Not a trained fraud model."""
from mcp.server.fastmcp import FastMCP

from mcp_servers._common import reports_errors, serve

mcp = FastMCP(name="rules")


@mcp.tool()
@reports_errors
def screen_transaction(
    amount_usd: float,
    transaction_type: str,
    account_age_days: int | None = None,
    typical_amount_usd: float | None = None,
) -> dict:
    """Check a transaction against simple review rules and list which ones fired.

    Leave account_age_days or typical_amount_usd empty if unknown; those rules are then skipped.
    """
    if amount_usd <= 0:
        raise ValueError("amount_usd must be positive")
    fired, skipped = [], []
    if typical_amount_usd is None or typical_amount_usd <= 0:
        skipped.append("amount_vs_typical")
    elif amount_usd > 5 * typical_amount_usd:
        fired.append(f"amount is {amount_usd / typical_amount_usd:.1f}x the account's typical amount")
    if account_age_days is None:
        skipped.append("new_account_large_amount")
    elif account_age_days < 30 and amount_usd > 10_000:
        fired.append("account under 30 days old moving more than $10,000")
    if transaction_type.strip().upper() == "WIRE" and amount_usd > 10_000:
        fired.append("wire over $10,000")
    if 9_000 <= amount_usd < 10_000:
        fired.append("just under $10,000 (possible structuring)")
    return {
        "review_suggested": bool(fired),
        "rules_fired": fired,
        "rules_skipped_missing_input": skipped,
        "note": "Hand-written rules for illustration. No accuracy has been measured.",
    }


if __name__ == "__main__":
    serve(mcp, "TRANSACTION_RULES_PORT", 8003)
