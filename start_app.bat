@echo off
title Intelligent Document Assistant Launcher
cd /d "%~dp0"

echo Starting FastAPI backend on http://127.0.0.1:8001 ...
start "RAG Backend (FastAPI)" cmd /k ".venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8001"

echo Waiting for backend to warm up...
timeout /t 4 /nobreak >nul

echo Starting Streamlit frontend on http://localhost:8501 ...
start "RAG Frontend (Streamlit)" cmd /k ".venv\Scripts\streamlit.exe run frontend/app.py"

echo Both services are launching! Open http://localhost:8501 in your browser.
