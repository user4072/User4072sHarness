# v19 benchmark chain: full run, then the two mechanism ablations.
#
# Stage 1  v19-full   244 theorems, skill reuse + error feedback ON
#                     (results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json,
#                      library results/v19_lemma_library.json)
# Stage 2  v19-nolib  first 100 theorems, reuse OFF, feedback ON
#                     (--library '' - the mechanism-A ablation)
# Stage 3  v19-nofb   first 100 theorems, reuse ON, feedback OFF
#                     (--no-error-feedback, its own fresh library - the
#                      mechanism-B ablation)
#
# All stages use the fixed dataset order (deployment-honest: the harness
# accumulates as it works), the v18 retry planner, and a fresh lemma
# library per run, so cross-theorem learning accumulates within a run
# only. Stage-2/3 task sets are prefixes of stage 1's, so matched-pair
# statistics on the intersection stay valid. Every stage is resumable:
# a crashed stage re-run picks up from its checkpoint.
#
# This script must itself be launched detached (Start-Process) so it
# survives Zed session closes; each stage is started with
# Start-Process -Wait so the GPU never doubles up.
$env:PYTHONIOENCODING = 'utf-8'
$repo = 'E:\projects\Harness1'
$py = "$repo\.venv\Scripts\python.exe"
$chainLog = "$repo\results\v19_chain.log"
$model = 'Goedel-Prover-V2-8B.Q8_0'

function Log($msg) {
  $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
  Add-Content -Path $chainLog -Value "[$stamp] $msg"
}

function Run-Stage($name, $argList, $logName) {
  # A branch switch mid-run leaves the working tree without the v19
  # experiment; every later stage would then fail instantly and the
  # chain would still claim completion. Guard before spending anything.
  if (-not (Test-Path "$repo\experiments\v19_minif2f_full.py")) {
    Log "$name ABORT: experiments\v19_minif2f_full.py missing from the working tree (branch switched?) - restore theorem-proving and relaunch"
    exit 1
  }
  Log "$name starting: $argList"
  $p = Start-Process -FilePath $py -ArgumentList $argList `
    -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "$repo\results\$logName" `
    -RedirectStandardError "$repo\results\$logName.err"
  if ($null -eq $p) {
    Log "$name ABORT: Start-Process failed to spawn (see v19_chain_err.log)"
    exit 1
  }
  # WaitForExit (not Wait-Process): the process object keeps its
  # ExitCode, so failures are visible in the chain log instead of blank.
  # PS 5.1 still sometimes leaves ExitCode null after WaitForExit; a null
  # would compare unequal to 0 and abort a SUCCESSFUL stage, so fall back
  # to the stage's own success line ('elapsed N min', printed by main()
  # only at exit 0) before deciding.
  $p.WaitForExit()
  $code = $null
  try { if ($p.HasExited) { $code = $p.ExitCode } } catch { $code = $null }
  if ($null -eq $code) {
    # ExitCode is unreadable for the venv's WindowsApps python shim even
    # after WaitForExit (observed live in the chain log: 'exit=' blank), so
    # the marker below is the primary signal, not a nicety.
    Start-Sleep -Milliseconds 500   # let PS finish draining the redirect
    $ok = $false
    if (Test-Path "$repo\results\$logName") {
      $ok = Select-String -Path "$repo\results\$logName" -Pattern '^elapsed ' -Quiet
    }
    if ($ok) { $code = 0; $verdict = 'success' } else { $code = 1; $verdict = 'no success line' }
    Log "$name finished: exit unreadable (PS 5.1 quirk); $verdict -> treating as exit $code"
  } else {
    Log "$name finished: exit=$code"
  }
  if ($code -ne 0) {
    Log "$name ABORT: nonzero exit - later stages share this breakage, so the chain stops here. All stages resume; fix and relaunch."
    exit 1
  }
  return $p.ExitCode
}

Log "v19 chain starting (full 244 -> nolib 100 -> nofb 100)"

try {
  $resp = Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' `
    -UseBasicParsing -TimeoutSec 10
  Log ("ollama health check: HTTP " + $resp.StatusCode)
} catch {
  Log ("ollama health check FAILED: " + $_.Exception.Message + " (aborting - start Ollama and re-launch)")
  exit 1
}

# Stage 1: the full 244-theorem run with both mechanisms on.
Run-Stage 'v19-full' @(
  '-u','-m','experiments.v19_minif2f_full',
  '--output', "results/v19_minif2f_full_$model.json",
  '--library', 'results/v19_lemma_library.json'
) 'v19_full.log'

# Stage 2: mechanism-A ablation (no library, feedback on), first 100.
# --no-library, never --library '': PowerShell 5.1's Start-Process
# rejects an ArgumentList containing an empty string (validation
# error, non-terminating, no process spawned), which is what silently
# skipped this stage on the first chain run.
Run-Stage 'v19-nolib' @(
  '-u','-m','experiments.v19_minif2f_full',
  '--limit','100',
  '--no-library',
  '--output', "results/v19_minif2f_nolib_$model.json"
) 'v19_nolib.log'

# Stage 3: mechanism-B ablation (feedback off, reuse on), first 100.
Run-Stage 'v19-nofb' @(
  '-u','-m','experiments.v19_minif2f_full',
  '--limit','100',
  '--no-error-feedback',
  '--library', 'results/v19_lemma_library_nofb.json',
  '--output', "results/v19_minif2f_nofb_$model.json"
) 'v19_nofb.log'

Log "v19 chain complete"
