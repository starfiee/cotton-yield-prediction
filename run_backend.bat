@echo off
title Backend

set ROOT="D:\Cotton Updated Project"
set PYTHONPATH=%ROOT%

echo Starting backend...
"C:\Users\Miraan Gee\anaconda\python.exe" -m uvicorn src.webapp.main:app --reload --host 0.0.0.0 --port 8000

pause
