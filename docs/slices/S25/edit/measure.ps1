# S25 7.4 (E2b): re-reading town after a one-building edit, before (the baseline binary), main
# before this task and after it, alternating run by run, each below normal priority; the load's
# mean over the 30 s before each run recorded. Usage:
#   powershell -File measure.ps1 -Bins <dir>,<dir>,<dir> -Names before,main,after -Out <dir>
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
Remove-Item Env:CAV_THREADS -ErrorAction SilentlyContinue
foreach ($rep in 1..$Reps) {
    foreach ($i in 0..($Bins.Count - 1)) {
        $q = Quiet
        $name = "edit-$($Names[$i])-$rep"
        $p = Start-Process (Join-Path $Bins[$i] "cav.exe") -ArgumentList @("bench", "read", "--scene", "town", "--edit", '"building 3"') `
            -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $Out "$name.out") -RedirectStandardError (Join-Path $Out "$name.err")
        $p.PriorityClass = 'BelowNormal'
        $null = $p.Handle
        $p.WaitForExit()
        $lines = (Get-Content (Join-Path $Out "$name.out") | Where-Object { $_ -match "^(fresh|edited|#)" }) -join " | "
        Say "$($Names[$i]) rep $rep exit $($p.ExitCode); $q; $lines"
    }
}
