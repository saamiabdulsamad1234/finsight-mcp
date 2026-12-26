import hmac
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from agents.graph import ConfigError, FinSight

load_dotenv()
log = logging.getLogger("finsight")


def require_key(x_api_key: str = Header(default="")):
    keys = [k.strip() for k in os.getenv("FINSIGHT_API_KEYS", "").split(",") if k.strip()]
    if not keys:
        if os.getenv("FINSIGHT_ALLOW_ANONYMOUS") == "1":
            return
        raise HTTPException(503, "Server has no FINSIGHT_API_KEYS configured")
    if not any(hmac.compare_digest(x_api_key.encode(), k.encode()) for k in keys):
        raise HTTPException(401, "Invalid or missing X-API-Key")


class Query(BaseModel):
    query: str = Field(min_length=3, max_length=2000)


class ToolCall(BaseModel):
    tool: str
    args: dict


class Answer(BaseModel):
    query: str
    answer: str
    tool_calls: list[ToolCall]
    ungrounded_figures: list[str]
    llm_turns: int
    latency_ms: float


def create_app(llm=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with FinSight(llm) as engine:
            app.state.engine = engine
            yield

    app = FastAPI(title="FinSight MCP", version="2.0.0", lifespan=lifespan)
    latencies: deque[float] = deque(maxlen=1000)
    counts = {"queries": 0, "errors": 0}
    started = time.monotonic()

    @app.get("/health")
    async def health():
        return {"status": "ok", "uptime_seconds": round(time.monotonic() - started, 1)}

    @app.get("/ready")
    async def ready(request: Request):
        """Pings each MCP server."""
        servers = await request.app.state.engine.server_status()
        if any(s != "up" for s in servers.values()):
            raise HTTPException(503, {"mcp_servers": servers})
        return {"mcp_servers": servers}

    @app.post("/query", response_model=Answer, dependencies=[Depends(require_key)])
    async def query(body: Query, request: Request):
        counts["queries"] += 1
        try:
            result = await request.app.state.engine.ask(body.query)
        except ConfigError as exc:
            counts["errors"] += 1
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            counts["errors"] += 1
            log.exception("query failed")
            raise HTTPException(502, "The analysis failed. See server logs.") from exc
        latencies.append(result["latency_ms"])
        return result

    @app.get("/metrics", dependencies=[Depends(require_key)])
    async def metrics():
        ordered = sorted(latencies)
        def pct(p):
            return ordered[min(len(ordered) - 1, int(p * len(ordered)))] if ordered else None
        return {**counts, "latency_samples": len(ordered), "p50_ms": pct(0.5), "p95_ms": pct(0.95)}

    return app


app = create_app()
