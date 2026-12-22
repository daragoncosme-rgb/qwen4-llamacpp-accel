# Clones llama.cpp (if needed), checks out the base commit and applies the patch series as commits.
# With the same base and the same patches the final commit hash is identical on every machine
# (fixed author/committer identity and dates).
#
#   .\scripts\windows\prepare.ps1                         # llama.cpp next to this repository, base of patches\series
#   .\scripts\windows\prepare.ps1 -LlamaDir D:\src\llama.cpp -Base b13605
param(
    [string]$LlamaDir = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'llama.cpp'),
    [string]$Base = 'feee865ca632e12074ea7bf8b40f4ea4b4de5499',   # a commit or a tag
    [string]$Branch = 'qwen4-accel'
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$patchDir = Join-Path $repoRoot 'patches'
$series = Get-Content (Join-Path $patchDir 'series') | Where-Object { $_.Trim() -ne '' -and -not $_.TrimStart().StartsWith('#') } | ForEach-Object { $_.Trim() }

function G { & git -c core.autocrlf=false -c safe.directory=* -C $LlamaDir @args; if ($LASTEXITCODE -ne 0) { throw "git $args failed ($LASTEXITCODE)" } }

if (-not (Test-Path (Join-Path $LlamaDir '.git'))) {
    Write-Host "Cloning llama.cpp into $LlamaDir ..." -ForegroundColor Cyan
    & git clone -c core.autocrlf=false --filter=blob:none https://github.com/ggml-org/llama.cpp.git $LlamaDir
    if ($LASTEXITCODE -ne 0) { throw 'git clone failed' }
}
if ((G status --porcelain --untracked-files=no) -ne $null) { throw "llama.cpp has uncommitted changes in $LlamaDir; commit or stash them first" }

Write-Host "Fetching $Base ..." -ForegroundColor Cyan
G fetch --no-tags origin $Base | Out-Null
G checkout -q -f -B $Branch 'FETCH_HEAD^{commit}' | Out-Null

$env:GIT_AUTHOR_NAME = 'qwen4-accel'; $env:GIT_AUTHOR_EMAIL = 'qwen4-accel@localhost'
$env:GIT_COMMITTER_NAME = 'qwen4-accel'; $env:GIT_COMMITTER_EMAIL = 'qwen4-accel@localhost'
$i = 0
foreach ($p in $series) {
    $i++
    $date = '2026-12-01T00:00:{0:D2}Z' -f $i
    $env:GIT_AUTHOR_DATE = $date; $env:GIT_COMMITTER_DATE = $date
    Write-Host "  applying $p"
    G am --3way --committer-date-is-author-date (Join-Path $patchDir $p) | Out-Null
}
$tip = (G rev-parse --short=12 HEAD)
Write-Host "Ready: $LlamaDir on branch $Branch = $Base + $($series.Count) patches (HEAD $tip)" -ForegroundColor Green
