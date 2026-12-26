import os
from functools import wraps

from data.providers import DataUnavailable


def reports_errors(fn):
    """Turn missing data into an explicit {"error": ...} the agent can read."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (DataUnavailable, ValueError) as exc:
            return {"error": str(exc)}
    return wrapper


def serve(mcp, port_env: str, default_port: int):
    if os.getenv("MCP_TRANSPORT", "stdio") == "http":
        mcp.settings.host = os.getenv("MCP_HOST", "127.0.0.1")
        mcp.settings.port = int(os.getenv(port_env, default_port))
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
