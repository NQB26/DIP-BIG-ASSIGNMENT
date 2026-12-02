# Start the local dashboard with the project's virtual environment if available.
param([string]$RunsDir = ".\runs", [int]$Port = 8000)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    $Python = Join-Path $Root ".venv\Scripts\python.exe"
    if (!(Test-Path $Python)) { $Python = "python" }
    Start-Process "http://127.0.0.1:$Port"
    & $Python .\src\dashboard\server.py --runs-dir $RunsDir --port $Port
} finally { Pop-Location }
