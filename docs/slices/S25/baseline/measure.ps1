# S25's baseline (TASK-S25-02): the measurements of docs/slices/S25.md §7.1, on a quiet PC.
# Usage: powershell -File measure.ps1 -Bin <folder with cav.exe> -Out <folder> [-Parts run,tower,read,fly]
#        [-Threads 1,8,default] [-Patience <minutes>]
# (Do not `tail -f` measure.log while it runs: the reader's lock makes the writes fail.)
# Each run below normal priority; before each, the load is watched until its mean over 30 s is
# under 15 % (at most -Patience minutes; then the run is taken and marked with its load).
param(
    [Parameter(Mandatory)] [string] $Bin,
    [Parameter(Mandatory)] [string] $Out,
    [string[]] $Parts = @("run", "tower", "read", "fly"),
    [string[]] $Threads = @("1", "8", "default"),
    [int] $Patience = 60
)
$ErrorActionPreference = "Continue"
# Through `powershell -File`, a list arrives as one word: split it.
$Parts = $Parts -split ","
$Threads = $Threads -split ","
$cav = Join-Path $Bin "cav.exe"
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out "measure.log"
$script:spent = $false

function Say($text) { $line = "$(Get-Date -Format s) $text"; $line; Add-Content $log $line }

# The mean and the most of the processor's load over the last 30 s, sampled each second. Waits
# for a quiet 30 s at most -Patience minutes; once that has run out, 5 minutes a run.
function Quiet {
    $since = Get-Date
    $limit = if ($script:spent) { [math]::Min(5, $Patience) } else { $Patience }
    while ($true) {
        $samples = 1..30 | ForEach-Object { (Get-CimInstance Win32_Processor).LoadPercentage; Start-Sleep -Milliseconds 700 }
        $mean = ($samples | Measure-Object -Average).Average
        $most = ($samples | Measure-Object -Maximum).Maximum
        if ($mean -lt 15) { return "load $([math]::Round($mean)) % (most $most)" }
        if (((Get-Date) - $since).TotalMinutes -gt $limit) { $script:spent = $true; return "LOAD $([math]::Round($mean)) % (most $most), not quiet" }
    }
}

# Runs cav with `args` below normal priority, its output to `name`.out/.err; returns the wall
# seconds and the peak working set, MB.
function Run-Cav([string[]] $argList, [string] $name, [hashtable] $env = @{}) {
    foreach ($k in $env.Keys) { Set-Item "Env:$k" $env[$k] }
    $started = Get-Date
    $p = Start-Process $cav -ArgumentList $argList -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $Out "$name.out") -RedirectStandardError (Join-Path $Out "$name.err")
    $p.PriorityClass = 'BelowNormal'
    $null = $p.Handle # kept, so that ExitCode can be read after the exit
    $peak = 0
    while (-not $p.HasExited) {
        try { $p.Refresh(); $peak = [math]::Max($peak, $p.PeakWorkingSet64) } catch {}
        Start-Sleep -Milliseconds 250
    }
    $p.WaitForExit()
    $wall = ((Get-Date) - $started).TotalSeconds
    foreach ($k in $env.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    [pscustomobject]@{ wall = $wall; peak_mb = [math]::Round($peak / 1MB); code = $p.ExitCode }
}

Remove-Item Env:CAV_THREADS, Env:CAV_GPU_TIMING -ErrorAction SilentlyContinue
Say "start; bin $Bin"

if ($Parts -contains "run") {
    foreach ($t in $Threads) {
        foreach ($rep in 1..3) {
            $q = Quiet
            $dir = Join-Path $Out "bundle-$t-$rep"
            Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue
            $env = if ($t -eq "default") { @{} } else { @{ CAV_THREADS = $t } }
            $r = Run-Cav @("run", "town", "--out", $dir) "run-$t-$rep" $env
            Say "run town threads $t rep $rep : wall $([math]::Round($r.wall, 2)) s peak $($r.peak_mb) MB exit $($r.code); $q"
        }
    }
}

if ($Parts -contains "tower") {
    foreach ($tol in "1e-2", "1e-4", "1e-6") {
        foreach ($rep in 1..3) {
            $q = Quiet
            $r = Run-Cav @("bench", "tower", "--scene", "town", "--tower", "1", "--tolerance", $tol) "tower-$tol-$rep"
            Say "tower 1 $tol rep $rep : $((Get-Content (Join-Path $Out "tower-$tol-$rep.out") | Select-Object -Last 1)); $q"
        }
    }
}

if ($Parts -contains "read") {
    foreach ($rep in 1..3) {
        $q = Quiet
        $r = Run-Cav @("bench", "read", "--scene", "town", "--twice", "--edit", "`"building 3`"" <# Start-Process joins words unquoted #>, "--threads", "1,8") "read-$rep"
        Say "read rep $rep (wall $([math]::Round($r.wall, 1)) s, exit $($r.code)); $q"
        Get-Content (Join-Path $Out "read-$rep.out") | ForEach-Object { Say "  $_" }
    }
}

if ($Parts -contains "fly") {
    $cache = Join-Path $Out "cache"
    $fly = @("bench", "flythrough", "--scene", "town", "--frames", "600", "--size", "1280x720", "--max-frame-ms", "1000", "--cache", $cache)
    # The region cache warmed first (not measured), so every run below reads the same cache.
    $r = Run-Cav ($fly + @("--read", "off", "--out", (Join-Path $Out "fly-warm.csv"))) "fly-warm"
    Say "fly warm-up exit $($r.code)"
    foreach ($threads in "default", "1") {
        foreach ($read in "off", "beside") {
            $env = if ($threads -eq "default") { @{} } else { @{ CAV_THREADS = $threads } }
            foreach ($rep in 1..3) {
                $q = Quiet
                $name = "fly-$read-$threads-$rep"
                $r = Run-Cav ($fly + @("--read", $read, "--out", (Join-Path $Out "$name.csv"))) $name $env
                Say "$name exit $($r.code) peak $($r.peak_mb) MB; $q"
            }
            $q = Quiet
            $name = "fly-$read-$threads-timed"
            $r = Run-Cav ($fly + @("--read", $read, "--out", (Join-Path $Out "$name.csv"))) $name ($env + @{ CAV_GPU_TIMING = "1" })
            Say "$name exit $($r.code) peak $($r.peak_mb) MB; $q"
        }
    }
}
Say "done"
