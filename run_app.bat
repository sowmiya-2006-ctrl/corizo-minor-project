@echo off
echo ============================================================
echo  Signal Pass/Fail Classifier  -  Launching Dashboard
echo ============================================================
echo.

set PYTHON="C:\Users\Sowmiya\AppData\Local\Programs\Python\Python312\python.exe"

echo [OK] Using Python at: %PYTHON%
echo [OK] Starting Streamlit ...
echo.
echo  Open your browser at:  http://localhost:8501
echo  Press Ctrl+C to stop.
echo.

%PYTHON% -m streamlit run app.py --server.port 8501
pause
