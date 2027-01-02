# Automated NFL refresh runner for gridironverse (matches hoopverse-nba-shadow-t30 pattern)
# Scheduled via Windows Task Scheduler (`gridironverse-nfl-refresh`):
#   - Mon 03:30 AM AEDT (Sun 11:30 AM ET — NFL Sunday T-90m official inactives window)
#   - Fri 10:15 AM AEDT (Thu 06:15 PM ET — TNF T-90m + weekend slate before betting shadow CLV)
#   - Wed 08:30 AM AEDT (post-MNF full ratings + R2 leaderboard rebuild when -FullRatings is passed)
param(
    [switch]$FullRatings,
    [switch]$FullPbp,
    [switch]$SkipSync
)

$ErrorActionPreference = "Stop"

$repoDir = Split-Path -Parent $PSScriptRoot
$cacheDir = "C:\dev\local_odds_cache\nfl"
$logDir = Join-Path $cacheDir "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
$logFile = Join-Path $logDir "refresh_$stamp.log"

$env:PYTHONPATH = "$repoDir\src"
$env:CLOUDFLARE_ACCOUNT_ID = "293a12bb23f882f48029d3fe35c6ec5a"
$pythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $pythonExe) { $pythonExe = "C:\Python313\python.exe" }

$totalSw = [System.Diagnostics.Stopwatch]::StartNew()

function Invoke-Step {
    param([string]$Label, [string[]]$ScriptArgs)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START: $Label" | Tee-Object -FilePath $logFile -Append
    & $pythonExe -u @ScriptArgs 2>&1 | Tee-Object -FilePath $logFile -Append
    $sw.Stop()
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($LASTEXITCODE) after $([math]::Round($sw.Elapsed.TotalSeconds, 1))s: $Label"
    }
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] OK ($([math]::Round($sw.Elapsed.TotalSeconds, 1))s): $Label" | Tee-Object -FilePath $logFile -Append
}

# 1) Refresh latest nflverse season parquets & rebuild PBP aggregates (preserves 2018-2025 cache)
if (-not $SkipSync) {
    Invoke-Step "Sync latest nflverse data & PBP aggregates" @("-c", "from gridiron_py.ingest import sync_nflverse_data, distill_pbp_aggregates; sync_nflverse_data(refresh_latest=True); distill_pbp_aggregates()")
}

# 2) Post-MNF full rebuild of skill/coach/referee ratings (Wednesday or explicit -FullRatings)
$isWed = ((Get-Date).DayOfWeek -eq [System.DayOfWeek]::Wednesday)
if ($FullRatings -or $isWed) {
    Invoke-Step "Rebuild all-position skill, coach & referee ratings" @("$repoDir\scripts\build_skill_ratings.py")
}

# 3) Export live upcoming Match v7 + Props v2.5 JSONs + append shadow_slate_log.jsonl
Invoke-Step "Export upcoming NFL matches, props & shadow log" @("$repoDir\scripts\export_upcoming.py", "--live-weather")

# 3b) Smart incremental advanced models: only rebuild full 9-year PBP models (~60-90s) when
#     -FullPbp is passed OR when the newest play_by_play_*.parquet is newer than nfl_coach_fourth_down.parquet.
#     Otherwise pass --futures-only (reuses feature_cache from Step 3, <1s!).
$fourthDownFile = Join-Path $cacheDir "nfl_coach_fourth_down.parquet"
$latestPbp = Get-ChildItem -Path $cacheDir -Filter "play_by_play_*.parquet" -File -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTimeUtc -Descending |
    Select-Object -First 1
$needFullPbp = $FullPbp.IsPresent -or (-not (Test-Path $fourthDownFile))
if (-not $needFullPbp -and $latestPbp) {
    $fourthDownMtime = (Get-Item $fourthDownFile).LastWriteTimeUtc
    if ($latestPbp.LastWriteTimeUtc -gt $fourthDownMtime) {
        $needFullPbp = $true
    }
}
if ($needFullPbp) {
    Invoke-Step "Build ALL advanced NFL PBP models & 10k-sim playoff futures" @("$repoDir\scripts\build_advanced_models.py")
} else {
    Invoke-Step "Build 10k-sim NFL playoff futures (--futures-only; PBP models up-to-date)" @("$repoDir\scripts\build_advanced_models.py", "--futures-only")
}

# 4) Export compact Snappy R2 parquets & upload in parallel to inthegame-data/nfl/ (when CF token is set)
if ($env:CLOUDFLARE_API_TOKEN) {
    Invoke-Step "Export & upload compact NFL R2 parquets" @("$repoDir\scripts\export_itg_r2.py", "--upload-r2")
} else {
    Invoke-Step "Export compact NFL R2 parquets (local only; CLOUDFLARE_API_TOKEN unset)" @("$repoDir\scripts\export_itg_r2.py")
}

# 5) Grade settled NFL shadow CLV & outcomes
Invoke-Step "Grade NFL shadow CLV & settled outcomes" @("$repoDir\scripts\grade_nfl_shadow_clv.py")

# 5b) Log & grade live Sportsbet NFL Futures shadow ledger (Division, Conference, Super Bowl)
$sbArchive = "C:\dev\local_odds_cache\sportsbet_archive"
if (Test-Path $sbArchive) {
    Invoke-Step "Log & grade NFL Futures shadow ledger" @("$repoDir\scripts\log_nfl_futures_shadow.py")
}

$totalSw.Stop()
"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] DONE (total $([math]::Round($totalSw.Elapsed.TotalSeconds, 1))s)" | Tee-Object -FilePath $logFile -Append
exit 0
