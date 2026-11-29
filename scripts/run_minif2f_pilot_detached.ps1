# v18 miniF2F pilot, detached from the launching shell's process tree so
# it survives Zed session closes. Resume-safe via the JSON checkpoint.
$env:PYTHONIOENCODING = 'utf-8'
Start-Process -FilePath 'E:\projects\Harness1\.venv\Scripts\python.exe' `
  -ArgumentList '-u','-m','experiments.minif2f_protocol',
    '--limit','18','--stratify',
    '--output','results/v18_minif2f_pilot.json',
    '--library','results/v18_lemma_library_pilot.json' `
  -WorkingDirectory 'E:\projects\Harness1' -WindowStyle Hidden `
  -RedirectStandardOutput 'E:\projects\Harness1\results\v18_pilot.log' `
  -RedirectStandardError 'E:\projects\Harness1\results\v18_pilot_err.log'
