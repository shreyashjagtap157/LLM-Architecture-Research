"""Check whether the laptop is on AC power (charging) or battery.

Usage:
    powershell -ExecutionPolicy Bypass -File scripts/check_power_status.ps1

Returns:
    Exit code 0  -> on AC power / charging (safe for GPU work)
    Exit code 1  -> on battery (GPU work should be avoided; use CPU)
    Prints a human-readable line.
"""

param([switch]$Quiet)

try {
    $battery = Get-CimInstance -Namespace root\cimv2 -ClassName Win32_Battery |
               Select-Object -First 1 BatteryStatus, EstimatedChargeRemaining
} catch {
    Write-Output "UNKNOWN: could not read Win32_Battery ($_.Exception.Message)"
    exit 2
}

if (-not $battery) {
    Write-Output "UNKNOWN: no battery object found (desktop?)"
    exit 2
}

$status = [int]$battery.BatteryStatus
$pct = [int]$battery.EstimatedChargeRemaining

# Win32_Battery BatteryStatus values:
# 1 = discharging, 2 = on AC (charging), 4 = fully charged, 8 = low, 16 = critical
$charging = $status -eq 2 -or $status -eq 4

if ($charging) {
    $label = "ON AC / CHARGING"
    $code = 0
} else {
    $label = "ON BATTERY"
    $code = 1
}

if (-not $Quiet) {
    Write-Output "Power: $label | BatteryStatus=$status | Charge=$pct%"
}

exit $code
