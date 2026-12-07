<#
.SYNOPSIS
  Prints the peak working set of each test of a tier, largest first (TASK for "test tiers
  memory-safe", docs/slices/S25.md section 7). For the owner's PC: the gpu tier could not be
  measured where the memory rule was written.

.DESCRIPTION
  Lists the tests with `cargo nextest list`, then runs each one alone, as nextest does (one process
  a test), and samples the process's working set every 50 ms; the peak is the largest sample. A
  sample can miss a spike shorter than 50 ms, so read a figure as a floor and keep the margin of
  `.config/nextest.toml`. Per test, and not parallel: a tier of 100 tests takes as long as they
  take run one after the other.

  Set each `gpu_` test's `threads-required` in `.config/nextest.toml` to
  ceil(1.5 x peak / 512 MB) (`xtask/src/guard.rs`, `slots_required`).

  Not run by anyone yet when it was written (the author had no Windows PC): if it fails, the fault
  is the script's and the figures are not to be trusted until it is mended.

.EXAMPLE
  scripts/test_peak_memory.ps1 -Filter 'test(gpu_)' -Top 30
#>
param(
    [string]$Filter = 'test(gpu_)',
    [int]$Top = 30,
    [int]$TimeoutSeconds = 600
)
$ErrorActionPreference = 'Stop'
$list = cargo nextest list --workspace --message-format json -E $Filter | ConvertFrom-Json
$results = @()
foreach ($suite in $list.'rust-suites'.PSObject.Properties) {
    $binary = $suite.Value.'binary-path'
    foreach ($name in $suite.Value.testcases.PSObject.Properties.Name) {
        $p = Start-Process -FilePath $binary -ArgumentList @('--exact', $name, '--nocapture') `
            -WorkingDirectory $suite.Value.cwd -NoNewWindow -PassThru
        $peak = 0
        $began = Get-Date
        while (-not $p.HasExited) {
            $p.Refresh()
            $peak = [Math]::Max($peak, $p.WorkingSet64)
            if (((Get-Date) - $began).TotalSeconds -gt $TimeoutSeconds) { $p.Kill(); break }
            Start-Sleep -Milliseconds 50
        }
        $results += [pscustomobject]@{
            PeakMB = [Math]::Round($peak / 1MB)
            Slots  = [Math]::Max(1, [Math]::Ceiling(1.5 * $peak / 512MB))
            Test   = "$($suite.Name) $name"
        }
    }
}
$results | Sort-Object PeakMB -Descending | Select-Object -First $Top | Format-Table -AutoSize
