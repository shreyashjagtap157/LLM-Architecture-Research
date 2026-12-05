"""GPU verification + real-corpus training in ONE process.

Stage A proves CUDA compute actually executes (same matmul on CPU vs GPU).
Stage B runs the real training loop on the approved TinyStories subset while
sampling nvidia-smi, so GPU utilisation, VRAM use and temperature are recorded
as evidence rather than guessed from Task Manager.

Usage: .\\.venv\\Scripts\\python.exe gpu_smoke.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# Must precede `import torch`: silences the per-matmul cuBLAS warning flood.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

# Apply resource limits AFTER torch imports.
from lab.resource_limits import apply_limits, guard_host_ram

_applied = apply_limits()
print(f"Resource limits applied: {_applied}")
guard_host_ram()

from lab.config import LabConfig
from lab.data.synthetic import SyntheticCorpus
from lab.models.dense import DenseDecoder
from lab.train.run import train_run

TRAIN_PATH = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-train.txt")
VALID_PATH = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-valid.txt")
OUT = Path("runs/gpu_check")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Deliberately larger than the old batch=4/d_model=64 config: tiny kernels finish
# in microseconds, so the GPU looks idle even while it is working.
TRAIN_CHARS = 400_000
VAL_CHARS = 40_000
BLOCK = 256
BATCH = 32
STEPS = 150
MAX_TEMP_C = 78.0  # abort before starting above this; laptop GPU


def nvidia_smi(*fields: str) -> list[str] | None:
    exe = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={','.join(fields)}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    return [v.strip() for v in out.stdout.strip().splitlines()[0].split(",")]


class GpuSampler(threading.Thread):
    """Poll GPU utilisation/temp/VRAM while training runs."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self._stop = threading.Event()
        self.max_util = 0.0
        self.max_temp = 0.0
        self.max_mem_mb = 0.0
        self.samples = 0

    def run(self) -> None:
        while not self._stop.is_set():
            vals = nvidia_smi("utilization.gpu", "temperature.gpu", "memory.used")
            if vals and len(vals) == 3:
                self.samples += 1
                self.max_util = max(self.max_util, float(vals[0]))
                self.max_temp = max(self.max_temp, float(vals[1]))
                self.max_mem_mb = max(self.max_mem_mb, float(vals[2]))
            self._stop.wait(0.25)

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=2)


def stage_a_compute() -> dict:
    """Same 512x512 matmul on CPU and GPU; GPU must be measurably faster."""
    torch.manual_seed(0)
    a = torch.randn(512, 512)
    b = torch.randn(512, 512)

    start = time.perf_counter()
    for _ in range(20):
        a @ b
    cpu_ms = (time.perf_counter() - start) * 1000 / 20

    ga, gb = a.to(DEVICE), b.to(DEVICE)
    for _ in range(5):  # warm up CUDA context / cuBLAS
        ga @ gb
    torch.cuda.synchronize()
    start_evt, end_evt = torch.cuda.Event(True), torch.cuda.Event(True)
    start_evt.record()
    for _ in range(20):
        ga @ gb
    end_evt.record()
    torch.cuda.synchronize()
    gpu_ms = start_evt.elapsed_time(end_evt) / 20

    assert ga.device.type == "cuda", "tensor did not land on GPU"
    return {"cpu_ms_per_matmul": round(cpu_ms, 3),
            "gpu_ms_per_matmul": round(gpu_ms, 4),
            "speedup": round(cpu_ms / gpu_ms, 1)}


def load_corpus() -> SyntheticCorpus:
    # Bounded prefix: the full file is ~1.9 GB and read_text() raises
    # MemoryError on it.
    with open(TRAIN_PATH, "r", encoding="utf-8") as handle:
        train_text = handle.read(TRAIN_CHARS)
    with open(VALID_PATH, "r", encoding="utf-8") as handle:
        val_text = handle.read(VAL_CHARS)
    vocab = tuple(sorted(set(train_text + val_text)))
    n_val = max(1, len(train_text) // 10)
    return SyntheticCorpus(
        text=train_text + val_text,
        vocab=vocab,
        train=train_text[:-n_val],
        val=train_text[-n_val:],
        test=val_text,
        kind="tinystories-real",
        seed=0,
        params={
            "source": "roneneldan/TinyStories",
            "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            "train_chars": len(train_text),
            "val_chars": len(val_text),
        },
    )


def main() -> int:
    print(f"torch {torch.__version__} | cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("FAIL: CUDA not available, refusing to run")
        return 1
    print(f"GPU: {torch.cuda.get_device_name(0)} | "
          f"VRAM {torch.cuda.get_device_properties(0).total_memory / 1024**2:.0f} MB")

    start_temp = nvidia_smi("temperature.gpu")
    temp0 = float(start_temp[0]) if start_temp else None
    print(f"GPU temperature before: {temp0} C")
    if temp0 is not None and temp0 > MAX_TEMP_C:
        print(f"ABORT: {temp0} C > {MAX_TEMP_C} C")
        return 1

    print("\n[Stage A] CUDA compute check")
    stage_a = stage_a_compute()
    print(json.dumps(stage_a, indent=2))

    print("\n[Stage B] real-corpus training on GPU")
    corpus = load_corpus()
    print(f"corpus: {len(corpus.vocab)} vocab, {len(corpus.train)} train chars, "
          f"{len(corpus.val)} val chars")

    model = DenseDecoder(len(corpus.vocab), block_size=BLOCK, n_layer=4,
                         n_head=6, d_model=192, dropout=0.0).to(DEVICE)
    probe = torch.zeros(BATCH, BLOCK, dtype=torch.long, device=DEVICE)
    _, probe_loss = model(probe, probe)
    probe_loss.backward()
    model.zero_grad(set_to_none=True)
    print(f"model params: {model.num_params():,} | probe device: {probe.device} | "
          f"allocated {torch.cuda.memory_allocated(0) / 1024**2:.1f} MB | "
          f"loss {float(probe_loss):.3f}")
    torch.cuda.reset_peak_memory_stats(0)

    config = LabConfig(
        name="gpu-check-tinystories",
        seed=7,
        model={"family": "dense", "block_size": BLOCK, "n_layer": 4,
               "n_head": 6, "d_model": 192, "dropout": 0.0},
        training={"max_steps": STEPS, "batch_size": BATCH, "lr": 3e-3,
                  "weight_decay": 0.01, "grad_clip": 1.0, "log_every": 25,
                  "eval_batches": 10},
        data={"kind": "tinystories-real", "vocab_size": len(corpus.vocab)},
        eval={"metrics": ["val_loss"]},
        resources={"device": "cuda"},
        tags=["real-corpus", "tinystories", "gpu"],
        dependencies={},
    )

    sampler = GpuSampler()
    sampler.start()
    try:
        record = train_run(config, model, corpus, seed=7,
                           output=OUT / "seed_7.json")
    finally:
        sampler.stop()

    curve = record["curve"]
    evidence = {
        "stage_a": stage_a,
        "device": record["environment"]["device"],
        "params": record["params"],
        "steps": STEPS,
        "train_loss_first": curve[0]["train_loss"] if curve else None,
        "train_loss_last": curve[-1]["train_loss"] if curve else None,
        "val_loss": record["val_loss"],
        "wall_clock_seconds": record["wall_clock_seconds"],
        "torch_memory_peak_mb": record["environment"]["cuda_memory_peak_mb"],
        "nvidia_smi_samples": sampler.samples,
        "max_gpu_util_pct": sampler.max_util,
        "max_process_gpu_mem_mb": sampler.max_mem_mb,
        "max_gpu_temp_c": sampler.max_temp,
        "temp_before_c": temp0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gpu_evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")

    print("\n[Evidence]")
    print(json.dumps(evidence, indent=2, sort_keys=True))

    ok = (
        record["environment"]["device"] == "cuda"
        and record["environment"]["cuda_memory_peak_mb"] > 0
        and stage_a["speedup"] > 2
        and evidence["train_loss_last"] < evidence["train_loss_first"]
    )
    print(f"\n{'PASS' if ok else 'FAIL'}: GPU executed training "
          f"(peak {evidence['torch_memory_peak_mb']:.0f} MB VRAM, "
          f"max util {sampler.max_util:.0f}%, max temp {sampler.max_temp:.0f} C)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
