# S25 TASK-S25-26 (I4 and M3 of the second interim review): in one quiet window, E7 (the town
# flythrough, the read off) and E4b/E1b (`cav bench read --scene town --twice --threads 1,8`), each
# alternated run by run with the baseline (target/s25-baseline), three runs each, below normal
# priority, the load over the 30 s before each run recorded. The two scripts are the ones §7.3 and
# §7.7 kept; their logs land beside this file.
#   powershell -File docs/slices/S25/review2/measure.ps1
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Resolve-Path (Join-Path $here "..\..\..\..")
$before = Join-Path $root "target\s25-baseline"
$after = Join-Path $root "target\s25-after-26"
& powershell -File (Join-Path $here "..\onebuffer\measure.ps1") -Bins "$before,$after" -Names "baseline,after" -Out (Join-Path $here "e7")
& powershell -File (Join-Path $here "..\store\measure.ps1") -Before $before -After $after -Out (Join-Path $here "read") -Parts read
