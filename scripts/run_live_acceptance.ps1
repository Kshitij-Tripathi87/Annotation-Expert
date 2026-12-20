<#
.SYNOPSIS
  Launch hosted API, probe model endpoints, and open the native top-right HUD alongside Edge.
.NOTES
  Never stores secrets in source control. Supply CVAT_HOST, CVAT_TOKEN, PVH_USER_TOKEN,
  and optional PVH_PLANNER_* / PVH_VERIFIER_* / PVH_DETECTOR_* via your shell environment.
#>
param(
  [string]$CvatUrl = "https://app.cvat.ai",
  [string]$BindHost = "127.0.0.1",
  [int]$Port = 8080,
  [string]$PythonExe = "python",
  [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"

Write-Host "1/3 Probing configured remote model endpoints..."
& $PythonExe scripts\verify_model_endpoints.py
if ($LASTEXITCODE -eq 2) {
  Write-Host "No remote model endpoints configured; API will run in deterministic perception mode." -ForegroundColor Yellow
}

if ($OpenBrowser) {
  Write-Host "Opening Microsoft Edge to $CvatUrl..."
  Start-Process "msedge.exe" $CvatUrl
}

Write-Host "2/3 Starting hosted FastAPI server on http://${BindHost}:${Port}..."
$apiProc = Start-Process -FilePath $PythonExe `
  -ArgumentList "-m", "uvicorn", "cvat_harness.server.asgi:build_app_from_env", "--factory", "--host", $BindHost, "--port", "$Port" `
  -PassThru

Start-Sleep -Seconds 2
try {
  Write-Host "3/3 Launching native top-right HUD..."
  & $PythonExe -m cvat_harness.agent.app --server-url "http://${BindHost}:${Port}"
} finally {
  if ($apiProc -and !$apiProc.HasExited) {
    Stop-Process -Id $apiProc.Id -Force
  }
}
