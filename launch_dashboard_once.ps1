# Starts the Streamlit dashboard detached if it is not already serving on port 8501.
# Designed to be called by Windows Task Scheduler at logon and every 5 minutes.
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

$env:TF_CPP_MIN_LOG_LEVEL = '3'
$env:TF_ENABLE_ONEDNN_OPTS = '0'
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'

try {
    $r = Invoke-WebRequest -Uri 'http://localhost:8501' -UseBasicParsing -TimeoutSec 3
    if ($r.StatusCode -eq 200) { exit 0 }
} catch { }

$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw "Virtual environment not found: $Python" }

$CmdLine = "`"$Python`" -m streamlit run app.py --server.headless true --server.port 8501"
$Out = ([wmiclass]"Win32_Process").Create($CmdLine, $Root)
if ($Out.ReturnValue -ne 0) { throw "Failed to start Streamlit (WMI error $($Out.ReturnValue))" }
