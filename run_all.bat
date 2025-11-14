@echo off
title Cotton Project - ALL

start "Backend" cmd /k ""C:\Users\Miraan Gee\anaconda\python.exe" -m uvicorn src.webapp.main:app --reload --host 0.0.0.0 --port 8000"
start "Frontend" cmd /k "cd /d D:\Cotton Updated Project\webapp_ui && python -m http.server 8080"

echo Both backend and frontend started!
pause
