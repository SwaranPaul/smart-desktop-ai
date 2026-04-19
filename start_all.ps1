# start_all.ps1

Write-Host "Starting Smart Desktop AI System..." -ForegroundColor Cyan

# 0. Restart Ollama cleanly
Write-Host "Restarting Ollama..." -ForegroundColor Yellow
taskkill /f /im "ollama.exe" 2>$null
taskkill /f /im "ollama app.exe" 2>$null
Start-Sleep -Seconds 2
Start-Process powershell -ArgumentList "-WindowStyle", "Hidden", "-Command", "ollama serve"

# Wait for Ollama to be ready
Write-Host "Waiting for Ollama to be ready..." -ForegroundColor Yellow
Start-Sleep -Seconds 5

# 1. Start Python API (FastAPI)
Write-Host "Starting Python AI Engine (Port 8000)..." -ForegroundColor Yellow
Start-Process uvicorn -ArgumentList "server:app","--port","8000","--reload" -NoNewWindow

# 2. Start Node Express Backend
Write-Host "Starting Node.js Backend Bridge (Port 3000)..." -ForegroundColor Yellow
Start-Process node -ArgumentList "server.js" -WorkingDirectory "backend" -NoNewWindow

# 3. Start React Frontend
Write-Host "Starting React Frontend (Port 5173)..." -ForegroundColor Yellow
Start-Process npm -ArgumentList "run","dev" -WorkingDirectory "frontend" -NoNewWindow

# 4. Start Python Core Overlay (Hotkey Listener)
Write-Host "Starting Python Core Overlay (Hotkey: Ctrl+Alt+Space)..." -ForegroundColor Yellow
Write-Host ""
Write-Host "==================================" -ForegroundColor Green
Write-Host " All services launching IN THIS TERMINAL!" -ForegroundColor Green
Write-Host " UI available at: http://localhost:5173" -ForegroundColor Cyan
Write-Host " Press Ctrl+C to stop everything." -ForegroundColor Red
Write-Host "==================================" -ForegroundColor Green
Write-Host ""

# Run main.py in the foreground so the terminal stays active
python main.py
