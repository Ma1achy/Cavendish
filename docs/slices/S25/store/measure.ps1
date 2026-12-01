# S25 7.3: before (baseline binary) and after, alternating, each below normal priority.
param([string] $Before, [string] $After, [string] $Out, [string[]] $Parts = @("run", "read"), [int] $Patience = 3)
$ErrorActionPreference = "Continue"
$Parts = $Parts -split ","
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out "measure.log"
function Say($text) { $line = "$(Get-Date -Format s) $text"; $line; Add-Content $log $line }
function Quiet {
    $since = Get-Date
    while ($true) {
        $samples = 1..30 | ForEach-Object { (Get-CimInstance Win32_Processor).LoadPercentage; Start-Sleep -Milliseconds 700 }
        $mean = ($samples | Measure-Object -Average).Average
        $most = ($samples | Measure-Object -Maximum).Maximum
        if ($mean -lt 15) { return "load $([math]::Round($mean)) % (most $most)" }
        if (((Get-Date) - $since).TotalMinutes -gt $Patience) { return "LOAD $([math]::Round($mean)) % (most $most), not quiet" }
    }
}
function Run-Cav([string] $cav, [string[]] $argList, [string] $name) {
    $started = Get-Date
    $p = Start-Process $cav -ArgumentList $argList -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $Out "$name.out") -RedirectStandardError (Join-Path $Out "$name.err")
    $p.PriorityClass = 'BelowNormal'
    $null = $p.Handle
    $peak = 0
    while (-not $p.HasExited) {
        try { $p.Refresh(); $peak = [math]::Max($peak, $p.PeakWorkingSet64) } catch {}
        Start-Sleep -Milliseconds 250
    }
    $p.WaitForExit()
    $wall = ((Get-Date) - $started).TotalSeconds
    [pscustomobject]@{ wall = $wall; peak_mb = [math]::Round($peak / 1MB); code = $p.ExitCode }
}
Remove-Item Env:CAV_THREADS -ErrorAction SilentlyContinue
$bins = [ordered]@{ before = (Join-Path $Before "cav.exe"); after = (Join-Path $After "cav.exe") }
if ($Parts -contains "run") {
    foreach ($rep in 1..3) {
        foreach ($which in $bins.Keys) {
            $q = Quiet
            $dir = Join-Path $Out "bundle-$which-$rep"
            Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue
            $r = Run-Cav $bins[$which] @("run", "town", "--out", $dir) "run-$which-$rep"
            Say "run town default $which rep $rep : wall $([math]::Round($r.wall, 2)) s peak $($r.peak_mb) MB exit $($r.code); $q"
        }
    }
}
if ($Parts -contains "read") {
    foreach ($rep in 1..3) {
        foreach ($which in $bins.Keys) {
            $q = Quiet
            $r = Run-Cav $bins[$which] @("bench", "read", "--scene", "town", "--twice", "--threads", "1,8") "read-$which-$rep"
            Say "read $which rep $rep (wall $([math]::Round($r.wall, 1)) s, peak $($r.peak_mb) MB, exit $($r.code)); $q"
            Get-Content (Join-Path $Out "read-$which-$rep.out") | ForEach-Object { Say "  $_" }
        }
    }
}
Say "done"
