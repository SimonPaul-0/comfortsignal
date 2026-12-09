$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    python -m venv .venv
}

$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
& $pythonPath -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw 'Dependency installation failed. Review the pip output above and try again.'
}

Write-Host 'ComfortSignal is starting at http://127.0.0.1:8000' -ForegroundColor Green
Write-Host 'Keep this window open while using the app. Press Ctrl+C to stop.'
& $pythonPath -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
