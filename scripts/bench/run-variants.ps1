# Starts llama-server once per variant and measures real chat speed (generation of a 300-token story,
# and prompt processing + generation with a ~9k-token prompt). Results are appended to a JSONL file.
#
#   .\scripts\bench\run-variants.ps1 -Exe .\bin-cuda\llama-server.exe -Model D:\models\qwen4.gguf -Variants .\scripts\bench\variants-example.txt
#
# Each line of the variants file:  name | arguments that change the base line   ('-remove X' drops option X)
# Variants already present in the results file are skipped, so the script can be re-run after a crash.
param(
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Variants,
    [string]$Results = '.\results.jsonl',
    [string]$LongPromptFile = '',          # any text of ~30 KB (e.g. source code); empty = skip the long test
    [int]$Port = 9190, [int]$Gen = 300, [int]$Ctx = 32768
)
$base = @('-m', $Model, '--port', "$Port", '--host', '127.0.0.1', '-ngl', '99', '-c', "$Ctx", '-t', '6', '-fa', 'on',
          '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0', '-b', '2048', '-ub', '512', '-np', '1', '--jinja',
          '--temp', '0.2', '--top-p', '0.95', '--top-k', '40', '--min-p', '0.05')
$flags = '--jinja', '--cont-batching', '--context-shift', '--spec-default', '--spec-draft-adaptive', '--no-mmap', '--mlock', '--no-warmup'

function Apply([string[]]$a0, [string]$changes) {
    $a = [System.Collections.Generic.List[string]]::new(); $a.AddRange($a0)
    $t = @([regex]::Matches($changes, '"[^"]*"|\S+') | ForEach-Object { $_.Value.Trim('"') })
    for ($i = 0; $i -lt $t.Count; $i++) {
        $isFlag = { param($j) ($flags -contains $t[$j]) -or ($j + 1 -ge $t.Count) -or ($t[$j + 1] -like '-*' -and $t[$j + 1] -notmatch '^-\d') }
        if ($t[$i] -eq '-remove') {
            $o = $t[++$i]; $k = $a.IndexOf($o)
            if ($k -ge 0) { if ($flags -contains $o -or $k + 1 -ge $a.Count -or ($a[$k + 1] -like '-*' -and $a[$k + 1] -notmatch '^-\d')) { $a.RemoveAt($k) } else { $a.RemoveRange($k, 2) } }
            continue
        }
        $o = $t[$i]; $k = $a.IndexOf($o)
        if (& $isFlag $i) { if ($k -lt 0) { $a.Add($o) } }
        else { $v = $t[++$i]; if ($k -ge 0) { $a[$k + 1] = $v } else { $a.Add($o); $a.Add($v) } }
    }
    , $a.ToArray()
}
function Ask($msgs, $max) {
    $b = @{ messages = $msgs; max_tokens = $max; stream = $false; cache_prompt = $false; seed = 42 } | ConvertTo-Json -Depth 6
    (Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType 'application/json; charset=utf-8' `
        -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 900).timings
}
$long = if ($LongPromptFile) { Get-Content $LongPromptFile -Raw } else { $null }

foreach ($line in Get-Content $Variants) {
    if ($line.Trim() -eq '' -or $line.TrimStart().StartsWith('#')) { continue }
    $name, $changes = $line -split '\|', 2; $name = $name.Trim(); $changes = "$changes".Trim()
    if ((Test-Path $Results) -and (Select-String -Path $Results -SimpleMatch ('"name":"' + $name + '"') -Quiet)) { continue }
    $args1 = Apply $base $changes
    $log = "log_$($name -replace '[^\w\-]', '_').txt"
    $q = ($args1 | ForEach-Object { if ($_ -match '[\s,"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join ' '
    $p = Start-Process -FilePath $Exe -ArgumentList $q -RedirectStandardError $log -RedirectStandardOutput "$log.out" -WindowStyle Hidden -PassThru
    $r = [ordered]@{ name = $name; changes = $changes; ok = $false }
    $sw = [Diagnostics.Stopwatch]::StartNew(); $ready = $false
    while ($sw.Elapsed.TotalSeconds -lt 420 -and -not $p.HasExited) {
        try { if ((Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/health" -TimeoutSec 3).StatusCode -eq 200) { $ready = $true; break } } catch {}
        Start-Sleep 3
    }
    $r.load_s = [int]$sw.Elapsed.TotalSeconds
    if (-not $ready) { $r.error = if ($p.HasExited) { 'exited: ' + ((Get-Content $log -Tail 4) -join ' / ') } else { 'not ready after 420 s' } }
    else {
        try {
            $null = Ask @(@{ role = 'user'; content = 'Hi' }) 8
            $t = Ask @(@{ role = 'user'; content = 'Write a story about a code editor that wants to travel to the moon.' }) $Gen
            $r.tg = [math]::Round($t.predicted_per_second, 2); $r.draft = "$($t.draft_n_accepted)/$($t.draft_n)"
            if ($long) {
                $t2 = Ask @(@{ role = 'user'; content = $long + "`n`nSummarize the text above in three sentences." }) 120
                $r.pp_long = [math]::Round($t2.prompt_per_second, 1); $r.pp_n = $t2.prompt_n; $r.tg_long = [math]::Round($t2.predicted_per_second, 2)
            }
            $r.ok = $true
        } catch { $r.error = "request: $($_.Exception.Message)" }
    }
    if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
    Start-Sleep 4
    ($r | ConvertTo-Json -Compress) | Out-File -Append -Encoding utf8 $Results
    "{0,-20} tg {1,6}  pp_long {2,7}  tg_long {3,6}  {4}" -f $name, $r.tg, $r.pp_long, $r.tg_long, $r.error
}
