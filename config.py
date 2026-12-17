import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
SECRET_KEY = os.getenv("SECRET_KEY", "finsight-dev-secret-change-in-prod")
ALGORITHM = os.getenv("ALGORITHM", "HS256")
TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", 30))

MARKET_DATA_PORT = int(os.getenv("MARKET_DATA_PORT", 8001))
SEC_FILING_PORT = int(os.getenv("SEC_FILING_PORT", 8002))
FRAUD_SIGNAL_PORT = int(os.getenv("FRAUD_SIGNAL_PORT", 8003))
PORTFOLIO_RISK_PORT = int(os.getenv("PORTFOLIO_RISK_PORT", 8004))
API_PORT = int(os.getenv("API_PORT", 8000))

MAX_AGENT_ITERATIONS = 6
LLM_TEMPERATURE = 0.1
LLM_MODEL = "gemini-1.5-flash"

USERS = {
    "analyst": {"password": "finsight123", "role": "analyst"},
    "admin": {"password": "admin123", "role": "admin"},
}
