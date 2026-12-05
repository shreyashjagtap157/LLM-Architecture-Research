# Power rule: CPU on battery, GPU when charging

## How to check charging status

```powershell
# Requires admin for Win32_Battery on some machines; try without first:
Get-CimInstance -Namespace root\cimv2 -ClassName Win32_Battery |
  Select-Object BatteryStatus, EstimatedChargeRemaining

# BatteryStatus: 1=discharging, 2=on AC/charging, 4=fully charged
```

There is also `scripts/check_power_status.ps1` (exit 0 = AC/charging → GPU OK; exit 1 = battery → CPU only).

## Current machine state

Last check (2026-12-05): `BatteryStatus=1` (discharging), `EstimatedChargeRemaining=100`.
→ Working on **CPU** this session.

## How training scripts enforce it

- `LAB_FORCE_CPU=1` in `lab/train/run.py` `get_device()` forces CPU even when CUDA is present.
- `run_real_corpus_mixer_ablation.py --cpu` sets `require_gpu=False` and skips temperature checks.
- `run_real_corpus_tinystories.py` still refuses CPU by default (GPU-only real-corpus contract).
- Resource limits in `lab/resource_limits.py` apply regardless: 2 torch threads, 1 interop thread, 2 CPU cores, below-normal priority, GPU memory fraction 75% when CUDA is used.

## Rule summary

| Power source | Device | Command example |
|--------------|--------|-----------------|
| Battery (discharging) | CPU | `LAB_FORCE_CPU=1 python run_real_corpus_mixer_ablation.py --cpu ...` |
| AC / charging | GPU | `python run_real_corpus_mixer_ablation.py ...` (no `--cpu`, no `LAB_FORCE_CPU`) |
