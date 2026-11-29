# Chain launcher for the v18 planner ablation (option a).
#
# Waits until the running single-draw v18 pilot
# (results/v18_minif2f_pilot.json) has exited, then launches the
# retry-planner arm as a fresh, independent 18-theorem run
# (results/v18_minif2f_retry.json + its own lemma library, so the arms
# cannot contaminate each other's library_hits). Both arms select the
# same theorems: --limit 18 --stratify is deterministic.
#
# This waiter must itself be launched detached (Start-Process) so it
# survives Zed session closes; the retry arm it launches via
# Start-Process survives this waiter's exit the same way.
$env:PYTHONIOENCODING = 'utf-8'
$repo = 'E:\projects\Harness1'
$chainLog = "$repo\results\v18_retry_chain.log"

function Log($msg) {
  $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
  Add-Content -Path $chainLog -Value "[$stamp] $msg"
}

Log "chain waiter started; polling for the single-draw pilot to exit"

while ($true) {
  $live = Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object {
      $_.CommandLine -and $_.CommandLine.Contains('experiments.minif2f_protocol')
    }
  if (-not $live) { break }
  Start-Sleep -Seconds 60
}

Log "no experiments.minif2f_protocol process alive: pilot finished or died"
Start-Sleep -Seconds 30
Log "grace period over; checking Ollama before launching the retry arm"

try {
  $resp = Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' `
    -UseBasicParsing -TimeoutSec 10
  Log ("ollama health check: HTTP " + $resp.StatusCode)
} catch {
  Log ("ollama health check FAILED: " + $_.Exception.Message + " (launching anyway; error records stay resumable)")
}

Start-Process -FilePath "$repo\.venv\Scripts\python.exe" `
  -ArgumentList '-u','-m','experiments.minif2f_protocol',
    '--limit','18','--stratify',
    '--planner-tries','3',
    '--output','results/v18_minif2f_retry.json',
    '--library','results/v18_lemma_library_retry.json' `
  -WorkingDirectory $repo -WindowStyle Hidden `
  -RedirectStandardOutput "$repo\results\v18_retry.log" `
  -RedirectStandardError "$repo\results\v18_retry_err.log"

Log "retry arm launched (results/v18_minif2f_retry.json, log results/v18_retry.log)"
Log "chain waiter exiting"
