@echo off
echo ============================================
echo   Starting QABot Hybrid Resolution System
echo ============================================

:: Activate virtual environment if it exists
if exist venv (
    call venv\Scripts\activate
    echo Virtual environment activated.
) else (
    echo No virtual environment found. Please install dependencies manually.
)

:: Start backend (FastAPI) in new window
start cmd /k "uvicorn backend_patched:app --host 0.0.0.0 --port 8000 --reload"

:: Start frontend (User Chat UI) in new window
start cmd /k "streamlit run frontend_patched.py --server.port 8501"

:: Start Agent Dashboard in new window
start cmd /k "streamlit run hybrid_resolution\agent_dashboard.py --server.port 8502"

echo All services are starting...
echo User Chat UI:      http://localhost:8501
echo Agent Dashboard:   http://localhost:8502
echo Backend API:       http://localhost:8000
