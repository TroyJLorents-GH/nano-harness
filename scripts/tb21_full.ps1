# Full 89-task Terminal-Bench 2.1 run for nano-harness.
#
# Default: one trial per task at 1.0x (official limits, no overrides), a
# research run. A leaderboard-shaped job follows harbor-framework/
# terminal-bench-2-1 leaderboard/SUBMIT.md: all tasks, >=5 trials each
# (-Attempts 5 = 445 trials), timeout_multiplier 1.0, no resource overrides,
# public Harbor Hub upload (-Upload; run `harbor auth login` once first),
# then `uv run lb submit <hub job url>` from that repo and a PR.
# As of 2026-09 community submissions to 2.1 are CLOSED (maintainer-run only).
#
# Scoring note: the official metric forces an errored trial (AgentTimeoutError
# etc.) to reward 0 even when the verifier would pass the workspace. Score
# BOTH numbers: raw verifier reward, and submission-equivalent with every
# errored trial zeroed.
#
# Usage (from repo root, fresh PowerShell, Docker running):
#   .\scripts\tb21_full.ps1                     # Opus 4.8, no deadline flag
#   .\scripts\tb21_full.ps1 -UseDeadline        # + self-imposed clean exits
#   .\scripts\tb21_full.ps1 -Model aws/claude5_opus
#
# Expect ~16h wall clock at -n 2. Resume an interrupted job with:
#   .venv\Scripts\harbor.exe job resume --job-path results\terminal-bench\<job>
param(
    [string]$Model = "aws/claude4_8_opus",
    [double]$TimeoutMult = 1.0,   # keep 1.0: submission rules forbid overrides
    [int]$Concurrent = 2,
    [int]$Attempts = 1,           # 5 = submission minimum
    [switch]$Upload,              # public Harbor Hub upload (needs auth login)
    [string]$JobName = "",
    [switch]$UseDeadline
)

Set-Location $PSScriptRoot\..

# Load .env (API key + gateway URL) into this process only.
Get-Content .env | ForEach-Object {
    if ($_ -match '^([^#=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1].Trim(), $Matches[2].Trim())
    }
}
# The ASU gateway token and endpoint travel together. An OPENAI_API_KEY
# inherited from the user environment (a real OpenAI key for some other
# project) is never valid against the ASU gateway: every trial 403s at
# iteration 1 with zero tokens used. When .env carries ASU credentials they
# win over anything inherited; the source is printed so this is visible.
if ($env:ASU_AIML_TOKEN -and $env:ASU_AIML_ENDPOINT) {
    $env:OPENAI_API_KEY  = $env:ASU_AIML_TOKEN
    $env:OPENAI_BASE_URL = $env:ASU_AIML_ENDPOINT -replace '/query/?$', '/v1'
}
if (-not $env:OPENAI_BASE_URL) { $env:OPENAI_BASE_URL = "https://api.openai.com/v1" }
Write-Host "API key source:   $(if ($env:ASU_AIML_TOKEN -and $env:OPENAI_API_KEY -eq $env:ASU_AIML_TOKEN) { 'ASU_AIML_TOKEN (.env)' } else { 'inherited OPENAI_API_KEY' })"
# Harbor writes result.json with the platform default encoding and crashes on
# unicode under Windows cp1252. Force UTF-8.
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
# Probe-verified: the gateway accepts >=64k output tokens. 16384 halves the
# continuation round trips on large file writes.
$env:NANO_MAX_TOKENS = "16384"
# Deadline-aware clean exits read each task's timeout host-side in the
# adapter. Opt-in, because Harbor does not expose that deadline to agents by
# design - a number produced with this flag is a research number.
if ($UseDeadline) { $env:NANO_USE_DEADLINE = "1" } else { Remove-Item Env:NANO_USE_DEADLINE -ErrorAction SilentlyContinue }

Write-Host "Model:            $Model"
Write-Host "OPENAI_BASE_URL:  $env:OPENAI_BASE_URL"
Write-Host "Deadline flag:    $(if ($UseDeadline) { 'ON (research run)' } else { 'off (no caveat)' })"
Write-Host "Attempts/task:    $Attempts$(if ($Upload) { '  (public Hub upload)' })"

if (-not $JobName) {
    $safe = $Model -replace '[/.]', '-'
    $stamp = Get-Date -Format "MMdd-HHmm"
    $JobName = "nano-tb21-full-$safe-$stamp"
}

$harborArgs = @(
    'run',
    '-d', 'terminal-bench/terminal-bench-2-1',
    '-a', 'eval.tb_agent:NanoAgent',
    '-m', $Model,
    '-o', 'results\terminal-bench',
    '--job-name', $JobName,
    '--timeout-multiplier', $TimeoutMult,
    '-n', $Concurrent,
    '-k', $Attempts,
    '-y'
)
if ($Upload) {
    if ($UseDeadline -or $Attempts -lt 5) {
        Write-Host "Note: this upload is not submission-shaped (needs -Attempts 5, no -UseDeadline)." -ForegroundColor Yellow
    }
    $harborArgs += @('--upload', '--public')
}

& .venv\Scripts\harbor.exe @harborArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nHarbor exited with code $LASTEXITCODE - the run FAILED." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "`nDone. Results: results\terminal-bench\$JobName\result.json"
Write-Host "Score BOTH: raw verifier reward, and submission-equivalent (errors zeroed)."
