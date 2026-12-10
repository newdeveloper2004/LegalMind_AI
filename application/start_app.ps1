# Start LegalMind: builds the web app if needed, then runs the API, which also serves the app.
#   .\start_app.ps1            -> open http://localhost:8000
#   .\start_app.ps1 -Dev       -> API on :8000 + React dev server with live reload on http://localhost:5173
param([switch]$Dev, [int]$Port = 8000)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# free the port if an old API is still running
$old = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($old) { Stop-Process -Id $old.OwningProcess -Force -ErrorAction SilentlyContinue; Start-Sleep 1 }

if (-not (Test-Path "web\node_modules")) { Push-Location web; npm install --no-fund --no-audit; Pop-Location }

if ($Dev) {
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\web'; npm run dev"
    Write-Host "Web app (dev): http://localhost:5173"
} else {
    Push-Location web; npm run build; Pop-Location
    Write-Host "LegalMind: http://localhost:$Port  (loading the search indexes takes ~15 s)"
}

# the virtual environment may be in application\ or in the repository folder above it
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" }
      elseif (Test-Path "..\.venv\Scripts\python.exe") { "..\.venv\Scripts\python.exe" } else { "python" }
& $py -m uvicorn api.main:app --host 127.0.0.1 --port $Port --log-level warning
