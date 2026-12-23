# Persistent launcher / watchdog for the Smart City Accident Risk Predictor dashboard.
# Keeps Streamlit running on http://localhost:8501 and restarts it if it exits.
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

$env:TF_CPP_MIN_LOG_LEVEL = '3'
$env:TF_ENABLE_ONEDNN_OPTS = '0'
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'

$Python = Join-Path $Root '.venv\Scripts\python.exe'
$OutLog = Join-Path $Root 'dashboard_server.log'
$ErrLog = Join-Path $Root 'dashboard_server.err'

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Virtual environment not found: $Python"
}

while ($true) {
    $proc = Start-Process -FilePath $Python `
        -ArgumentList @('-m', 'streamlit', 'run', 'app.py', '--server.headless', 'true', '--server.port', '8501') `
        -WorkingDirectory $Root -PassThru `
        -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog

    $proc.WaitForExit()
    Start-Sleep -Seconds 3
}
