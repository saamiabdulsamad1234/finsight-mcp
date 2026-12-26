"""Live evaluation. Needs GEMINI_API_KEY, SEC_USER_AGENT and network access.

    python -m evals.run            # writes evals/results.json

Measures whether the right tools were called and whether the figures in each
answer came from tool output. It does not measure factual accuracy overall.
"""
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from agents.graph import FinSight
from agents.grounding import ungrounded_figures

HERE = Path(__file__).parent


def score(case: dict, result: dict) -> dict:
    called = {c["tool"] for c in result["tool_calls"]}
    expected = set(case["expected_tools"])
    grounded = not result["ungrounded_figures"]
    if case.get("must_have_no_figures"):
        grounded = not ungrounded_figures(result["answer"], [case["query"]])
    return {"id": case["id"], "tool_recall": len(called & expected) / len(expected),
            "grounded": grounded, "ungrounded_figures": result["ungrounded_figures"],
            "tools": sorted(called), "latency_ms": result["latency_ms"], "answer": result["answer"]}


async def main():
    load_dotenv()
    rows = []
    async with FinSight() as engine:
        for case in json.loads((HERE / "cases.json").read_text()):
            try:
                rows.append(score(case, await engine.ask(case["query"])))
            except Exception as exc:
                rows.append({"id": case["id"], "tool_recall": 0.0, "grounded": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            print(rows[-1]["id"], rows[-1]["tool_recall"], rows[-1]["grounded"], rows[-1].get("error", ""))
    n = len(rows)
    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": os.getenv("FINSIGHT_MODEL", "gemini-flash-latest"),
        "cases": n,
        "mean_tool_recall": round(sum(r["tool_recall"] for r in rows) / n, 3),
        "grounded_rate": round(sum(r["grounded"] for r in rows) / n, 3),
        "errors": sum("error" in r for r in rows),
        "results": rows,
    }
    (HERE / "results.json").write_text(json.dumps(summary, indent=2))
    print({k: v for k, v in summary.items() if k != "results"})


if __name__ == "__main__":
    asyncio.run(main())
