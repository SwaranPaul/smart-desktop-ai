# start_all.ps1

Write-Host "Starting Smart Desktop AI System..." -ForegroundColor Cyan

# 1. Start Python API (FastAPI)
Write-Host "Starting Python AI Engine (Port 8000)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "uvicorn server:app --port 8000 --reload"

# 2. Start Node Express Backend
Write-Host "Starting Node.js Backend Bridge (Port 3000)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd backend; node server.js"

# 3. Start React Frontend
Write-Host "Starting React Frontend (Port 5173)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd frontend; npm run dev"

Write-Host ""
Write-Host "==================================" -ForegroundColor Green
Write-Host " All services launching in background windows!" -ForegroundColor Green
Write-Host " UI available at: http://localhost:5173" -ForegroundColor Cyan
Write-Host "==================================" -ForegroundColor Green
