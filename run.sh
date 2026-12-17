#!/bin/bash

echo "Starting FinSight MCP..."

if [ ! -f .env ]; then
    cp .env.example .env
    echo ".env created from .env.example — add your GEMINI_API_KEY"
fi

pip install -r requirements.txt -q

uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload &
API_PID=$!

sleep 2

streamlit run ui/app.py --server.port 8501 &
UI_PID=$!

echo ""
echo "FinSight MCP is running"
echo "  API:  http://localhost:8000"
echo "  Docs: http://localhost:8000/docs"
echo "  UI:   http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop"

trap "kill $API_PID $UI_PID 2>/dev/null; exit" SIGINT SIGTERM
wait
