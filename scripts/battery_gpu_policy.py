#!/usr/bin/env python3
"""Battery-aware GPU training gate for llm-architecture-research.

Rules (per lab resource policy):
- Battery discharging (BatteryStatus=1): CPU only, GPU blocked.
- Battery charging (BatteryStatus=2): GPU allowed.
- Battery full/charging done (BatteryStatus=4): GPU allowed.

Exit codes:
  0 = GPU OK (charging)
  1 = CPU only (battery discharging)
"""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import wmi  # type: ignore

        battery = wmi.WMI().Win32_Battery()[0]
        status = int(battery.BatteryStatus)
        pct = int(battery.EstimatedChargeRemaining)
    except Exception:  # fallback to PowerShell
        import subprocess
        import json

        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance -Namespace root/cimv2 -ClassName Win32_Battery "
                "| Select-Object BatteryStatus, EstimatedChargeRemaining "
                "| ConvertTo-Json",
            ],
            text=True,
        )
        data = json.loads(out)
        if isinstance(data, list):
            status = int(data[0]["BatteryStatus"])
            pct = int(data[0]["EstimatedChargeRemaining"])
        else:
            status = int(data["BatteryStatus"])
            pct = int(data["EstimatedChargeRemaining"])

    print(f"BatteryStatus={status} charge={pct}%")

    # BatteryStatus: 1=discharging, 2=charging, 4=fully charged
    CHARGING = {2, 4}

    if status in CHARGING:
        print("GPU: ALLOWED (charging)")
        return 0
    else:
        print("GPU: BLOCKED (battery discharging) — CPU only")
        return 1


if __name__ == "__main__":
    sys.exit(main())
