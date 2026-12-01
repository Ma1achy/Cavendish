# S25 TASK-S25-11 (E7): the town flythrough, the read off, default threads, binaries alternated run
# by run (before = the baseline), each below normal priority, the load's mean over the 30 s before
# each run recorded; then one run each with GPU timestamps (CAV_GPU_TIMING=1). Usage:
#   powershell -File measure.ps1 -Bins <dir>,<dir>,... -Names a,b,... -Out <dir> [-Reps 3]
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
function Fly($i, $name, $timed) {
    $cache = Join-Path $Out "cache-$($Names[$i])"
    $args = @("bench", "flythrough", "--scene", "town", "--frames", "600", "--size", "1280x720", "--max-frame-ms", "1000", "--cache", $cache, "--read", "off", "--out", (Join-Path $Out "$name.csv"))
    if ($timed) { $env:CAV_GPU_TIMING = "1" } else { Remove-Item Env:CAV_GPU_TIMING -ErrorAction SilentlyContinue }
    $p = Start-Process (Join-Path $Bins[$i] "cav.exe") -ArgumentList $args -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $Out "$name.out") -RedirectStandardError (Join-Path $Out "$name.err")
    $p.PriorityClass = 'BelowNormal'
    $null = $p.Handle
    $p.WaitForExit()
    Remove-Item Env:CAV_GPU_TIMING -ErrorAction SilentlyContinue
    return $p.ExitCode
}
Remove-Item Env:CAV_THREADS -ErrorAction SilentlyContinue
foreach ($i in 0..($Bins.Count - 1)) { $code = Fly $i "warm-$($Names[$i])" $false; Say "warm $($Names[$i]) exit $code" }
foreach ($rep in 1..$Reps) {
    foreach ($i in 0..($Bins.Count - 1)) {
        $q = Quiet
        $name = "fly-$($Names[$i])-$rep"
        $code = Fly $i $name $false
        $sum = (Get-Content (Join-Path $Out "$name.csv") | Where-Object { $_ -match "^#   (ms|cpu_ms|encode_ms) " }) -join " |"
        Say "$name exit $code; $q; $sum"
    }
}
foreach ($i in 0..($Bins.Count - 1)) {
    $q = Quiet
    $name = "fly-$($Names[$i])-timed"
    $code = Fly $i $name $true
    $sum = (Get-Content (Join-Path $Out "$name.csv") | Where-Object { $_ -match "^#   gpu_" }) -join " |"
    Say "$name exit $code; $q; $sum"
}
Say "done"
