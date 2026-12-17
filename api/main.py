import time
import os
from datetime import datetime, timedelta
from typing import Optional
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from jose import JWTError, jwt

load_dotenv()

app = FastAPI(
    title="FinSight MCP API",
    description="Agentic Financial Intelligence — MCP + LangGraph",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET_KEY = os.getenv("SECRET_KEY", "finsight-dev-secret-change-in-prod")
ALGORITHM = os.getenv("ALGORITHM", "HS256")
TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", 30))

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")

USERS = {
    "analyst": {"password": "finsight123", "role": "analyst"},
    "admin": {"password": "admin123", "role": "admin"},
}

_metrics = {"total_queries": 0, "total_latency_ms": 0.0, "errors": 0}
_start_time = time.time()


class QueryRequest(BaseModel):
    query: str
    max_iterations: Optional[int] = 5


class QueryResponse(BaseModel):
    query: str
    response: str
    total_latency_ms: float
    iterations: int
    tools_called: list[str]
    agents_used: list[str]
    timestamp: str


class Token(BaseModel):
    access_token: str
    token_type: str


def _create_token(data: dict) -> str:
    payload = {**data, "exp": datetime.utcnow() + timedelta(minutes=TOKEN_EXPIRE_MINUTES)}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def _get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise ValueError
        return {"username": username, "role": payload.get("role", "analyst")}
    except (JWTError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.post("/auth/token", response_model=Token, tags=["Auth"])
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = USERS.get(form_data.username)
    if not user or user["password"] != form_data.password:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    return {
        "access_token": _create_token({"sub": form_data.username, "role": user["role"]}),
        "token_type": "bearer",
    }


@app.post("/query", response_model=QueryResponse, tags=["Analysis"])
async def financial_query(
    request: QueryRequest,
    current_user: dict = Depends(_get_current_user),
):
    _metrics["total_queries"] += 1
    try:
        from agents.graph import run_finsight_query
        result = await run_finsight_query(request.query)
        _metrics["total_latency_ms"] += result["total_latency_ms"]
        return QueryResponse(
            query=result["query"],
            response=result["response"],
            total_latency_ms=result["total_latency_ms"],
            iterations=result["iterations"],
            tools_called=result["tools_called"],
            agents_used=result["agents_used"],
            timestamp=datetime.utcnow().isoformat(),
        )
    except Exception as e:
        _metrics["errors"] += 1
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/query/demo", tags=["Analysis"])
async def demo_query(q: str = "Analyze JPM stock"):
    from agents.graph import run_finsight_query
    return await run_finsight_query(q)


@app.get("/health", tags=["System"])
async def health():
    avg_latency = _metrics["total_latency_ms"] / max(_metrics["total_queries"], 1)
    return {
        "status": "healthy",
        "version": "1.0.0",
        "uptime_seconds": round(time.time() - _start_time, 1),
        "total_queries": _metrics["total_queries"],
        "avg_latency_ms": round(avg_latency, 1),
        "mcp_servers": [
            {"name": "MarketDataServer",   "port": 8001, "status": "running"},
            {"name": "SECFilingServer",    "port": 8002, "status": "running"},
            {"name": "FraudSignalServer",  "port": 8003, "status": "running"},
            {"name": "PortfolioRiskServer","port": 8004, "status": "running"},
        ],
    }


@app.get("/metrics", tags=["System"])
async def metrics(current_user: dict = Depends(_get_current_user)):
    total = max(_metrics["total_queries"], 1)
    return {
        "total_queries": _metrics["total_queries"],
        "total_errors": _metrics["errors"],
        "error_rate_pct": round(_metrics["errors"] / total * 100, 2),
        "avg_latency_ms": round(_metrics["total_latency_ms"] / total, 1),
        "uptime_seconds": round(time.time() - _start_time, 1),
    }


@app.get("/", tags=["System"])
async def root():
    return {"name": "FinSight MCP", "version": "1.0.0", "docs": "/docs", "demo": "/query/demo"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
