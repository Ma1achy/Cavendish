# S25 TASK-S25-10 (E5b): the town flythrough, before (the baseline binary) and after, alternating
# run by run, read off, default threads and CAV_THREADS=1, each below normal priority; the load's
# mean over the 30 s before each run recorded. Usage:
#   powershell -File measure.ps1 -Bins <dir>,<dir> -Names before,after -Out <dir> [-Reps 3]
param([string[]] $Bins, [string[]] $Names, [string] $Out, [int] $Reps = 3, [int] $Patience = 3)
$ErrorActionPreference = "Continue"
$Bins = $Bins -split ","
$Names = $Names -split ","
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
function Fly($i, $name, $threads) {
    $cache = Join-Path $Out "cache-$($Names[$i])"
    $args = @("bench", "flythrough", "--scene", "town", "--frames", "600", "--size", "1280x720", "--max-frame-ms", "1000", "--cache", $cache, "--read", "off", "--out", (Join-Path $Out "$name.csv"))
    if ($threads -eq "1") { $env:CAV_THREADS = "1" } else { Remove-Item Env:CAV_THREADS -ErrorAction SilentlyContinue }
    $p = Start-Process (Join-Path $Bins[$i] "cav.exe") -ArgumentList $args -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $Out "$name.out") -RedirectStandardError (Join-Path $Out "$name.err")
    $p.PriorityClass = 'BelowNormal'
    $null = $p.Handle
    $p.WaitForExit()
    Remove-Item Env:CAV_THREADS -ErrorAction SilentlyContinue
    return $p.ExitCode
}
foreach ($i in 0..($Bins.Count - 1)) { $code = Fly $i "warm-$($Names[$i])" "default"; Say "warm $($Names[$i]) exit $code" }
foreach ($threads in "default", "1") {
    foreach ($rep in 1..$Reps) {
        foreach ($i in 0..($Bins.Count - 1)) {
            $q = Quiet
            $name = "fly-$($Names[$i])-$threads-$rep"
            $code = Fly $i $name $threads
            $sum = (Get-Content (Join-Path $Out "$name.csv") | Where-Object { $_ -match "^#   (ms|cpu_ms|poll_ms|mesh_ms) " }) -join " |"
            Say "$name exit $code; $q; $sum"
        }
    }
}
Say "done"
