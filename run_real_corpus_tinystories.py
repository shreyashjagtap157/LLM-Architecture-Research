"""Real-corpus SLM training on TinyStories: GPU-only, RAM-capped, resumable.

Train a small dense decoder on the approved TinyStories corpus
(datasets/approved/roneneldan-TinyStories/v1.0/) on CUDA.

Resource contract
    * CPU training is refused: no CUDA -> exit, never fall back to CPU.
    * Host (RAM) growth for data/batches is capped at 512 MB. The 1.9 GB corpus
      is read as a bounded prefix, never loaded whole (read_text() raises
      MemoryError on it).
    * Everything else (weights, activations, gradients) lives in VRAM on the
      4 GB RTX 3050.

Pause / resume
    A checkpoint is written every CHECKPOINT_EVERY steps. Training stops at the
    next checkpoint if this file exists:

        runs/real-corpus/PAUSE

    Resume:

        python run_real_corpus_tinystories.py --resume             # seed 7
        python run_real_corpus_tinystories.py --resume --seed 8

Honesty note (§5.4): a finished run establishes trainability and feasibility on
real data, not model-quality superiority. Dataset-rights gate was opened by
human approval of roneneldan/TinyStories revision f54c09fd.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

# Must precede `import torch`: silences the per-matmul cuBLAS warning flood and
# keeps the CPU-side runtime to a single thread / small footprint.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["LAB_REQUIRE_GPU"] = "1"  # never train on CPU
# CPU budget: 2 logical cores for everything this process does.
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["LAB_TORCH_THREADS"] = "2"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

# Apply resource limits AFTER torch imports (set_num_threads needs torch loaded).
from lab.resource_limits import apply_limits, guard_host_ram

_applied = apply_limits()
print(f"Resource limits applied: {_applied}")
guard_host_ram()  # abort if host RAM already over budget

from lab.config import LabConfig
from lab.data.synthetic import SyntheticCorpus
from lab.experiment import run_experiment
from lab.models.dense import DenseDecoder
from lab.train.run import TrainingPaused, train_run

TRAIN_PATH = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-train.txt")
VALID_PATH = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-valid.txt")
OUTPUT_DIR = Path("runs/real-corpus")
PAUSE_FILE = OUTPUT_DIR / "PAUSE"

TRAIN_CHARS = 400_000  # ~0.4 MB of text, not the 1.9 GB file
VAL_CHARS = 40_000
MAX_RAM_MB = 512  # host-side growth budget for data + batches
MAX_CPU_CORES = 2  # process affinity: at most 2 logical cores
CPU_PRIORITY_BELOW_NORMAL = 0x00004000

# Sized so the GPU does real work per step at the cost of VRAM, not RAM.
BLOCK = 256
BATCH = 32
STEPS = 400
CHECKPOINT_EVERY = 100
MAX_TEMP_C = 80.0  # laptop GPU; abort before starting above this

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _apply_cpu_limits(cores: int = MAX_CPU_CORES) -> None:
    """Cap the process to `cores` logical CPUs and below-normal priority.

    Affinity covers all CPU work in the process (tokeniser, batching, Python),
    not just the torch thread pool.
    """
    torch.set_num_threads(cores)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialised
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL

    handle = kernel32.GetCurrentProcess()
    if not kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t((1 << cores) - 1)):
        print(f"warning: could not restrict CPU affinity to {cores} cores")
    if not kernel32.SetPriorityClass(handle, CPU_PRIORITY_BELOW_NORMAL):
        print("warning: could not lower process priority")


def _rss_mb() -> float:
    """Current process working set in MB (Windows) or peak RSS (POSIX)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return -1.0
        return counters.WorkingSetSize / 1024**2
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _nvidia_smi(*fields: str) -> list[str] | None:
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
    """Poll GPU utilisation / temperature / VRAM while training runs."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self._halt = threading.Event()
        self.max_util = 0.0
        self.max_temp = 0.0
        self.max_mem_mb = 0.0
        self.samples = 0

    def run(self) -> None:
        while not self._halt.is_set():
            vals = _nvidia_smi("utilization.gpu", "temperature.gpu", "memory.used")
            if vals and len(vals) == 3:
                self.samples += 1
                self.max_util = max(self.max_util, float(vals[0]))
                self.max_temp = max(self.max_temp, float(vals[1]))
                self.max_mem_mb = max(self.max_mem_mb, float(vals[2]))
            self._halt.wait(0.5)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


def _read_prefix(path: Path, limit: int) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read(limit)


def _load_real_corpus() -> SyntheticCorpus:
    train_text = _read_prefix(TRAIN_PATH, TRAIN_CHARS)
    val_text = _read_prefix(VALID_PATH, VAL_CHARS)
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
            "subset": True,
            "max_host_ram_mb": MAX_RAM_MB,
        },
    )


def _config(name: str, seed: int, vocab_size: int) -> LabConfig:
    return LabConfig(
        name=name,
        seed=seed,
        model={
            "family": "dense",
            "block_size": BLOCK,
            "n_layer": 4,
            "n_head": 6,
            "d_model": 192,
            "dropout": 0.0,
        },
        training={
            "max_steps": STEPS,
            "batch_size": BATCH,
            "lr": 3e-3,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "log_every": 25,
            "eval_batches": 20,
            "checkpoint_every": CHECKPOINT_EVERY,
            "pause_file": str(PAUSE_FILE),
            "require_gpu": True,
        },
        data={
            "kind": "tinystories-real",
            "vocab_size": vocab_size,
            "source": "roneneldan/TinyStories",
            "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            "subset": True,
        },
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": STEPS, "device": "cuda", "max_host_ram_mb": MAX_RAM_MB},
        tags=["real-corpus", "tinystories", "gpu"],
        dependencies={},
    )


def _model(vocab_size: int) -> DenseDecoder:
    return DenseDecoder(vocab_size, block_size=BLOCK, n_layer=4, n_head=6,
                        d_model=192, dropout=0.0)


def main(argv: list[str]) -> int:
    if not torch.cuda.is_available():
        print("REFUSED: CUDA not available. CPU training is disabled for this script.")
        return 1

    resume = "--resume" in argv
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 7

    baseline_ram = _rss_mb()
    _apply_cpu_limits()
    print(f"torch {torch.__version__} | GPU: {torch.cuda.get_device_name(0)} | "
          f"VRAM {torch.cuda.get_device_properties(0).total_memory / 1024**2:.0f} MB")
    print(f"host RAM after import: {baseline_ram:.0f} MB (budget for data: {MAX_RAM_MB} MB)")
    print(f"CPU: max {MAX_CPU_CORES} logical cores, below-normal priority, "
          f"torch threads={torch.get_num_threads()}")

    temp = _nvidia_smi("temperature.gpu")
    temp = float(temp[0]) if temp else None
    if temp is not None:
        print(f"GPU temperature before: {temp:.1f} C")
        if temp > MAX_TEMP_C:
            print(f"ABORT: {temp:.1f} C exceeds {MAX_TEMP_C} C")
            return 1

    corpus = _load_real_corpus()
    ram_used = _rss_mb() - baseline_ram
    print(f"corpus: {len(corpus.vocab)} vocab, {len(corpus.train)} train chars, "
          f"{len(corpus.val)} val chars | device={DEVICE}")
    print(f"host RAM for corpus: {ram_used:.1f} MB")
    if ram_used > MAX_RAM_MB:
        print(f"ABORT: corpus used {ram_used:.0f} MB > {MAX_RAM_MB} MB host budget")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sampler = GpuSampler()
    sampler.start()
    try:
        if resume:
            checkpoint = OUTPUT_DIR / f"seed_{seed}.json.ckpt"
            base = _config(f"lab-real-tinystories-seed{seed}", seed, len(corpus.vocab))
            training = dict(base.training, resume_from=str(checkpoint))
            config = LabConfig(
                version=base.version, name=base.name, seed=base.seed,
                model=base.model, training=training, data=base.data,
                eval=base.eval, resources=base.resources,
                tags=base.tags, dependencies=base.dependencies,
            )
            record = train_run(
                config, _model(len(corpus.vocab)), corpus, seed=seed,
                output=OUTPUT_DIR / f"resumed_seed_{seed}.json",
            )
            result = {"run_records": [record], "registry_chain_valid": None}
        else:
            result = run_experiment(
                _config("lab-real-tinystories", 7, len(corpus.vocab)),
                corpus=corpus,
                seeds=[7, 8],
                output_dir=OUTPUT_DIR,
                registry_path=OUTPUT_DIR / "registry.jsonl",
                hypothesis=(
                    "Dense decoder trains on real TinyStories corpus on GPU "
                    "(feasibility, no superiority claim)"
                ),
                controls=[],
                gate="lab_real_corpus_tinystories",
                experiment_id="lab-real-tinystories-001",
            )
    except TrainingPaused as exc:
        print(f"\nPAUSED: {exc}")
        print(f"Resume with: python run_real_corpus_tinystories.py --resume --seed {seed}")
        return 0
    finally:
        try:
            sampler.stop()
        except Exception:  # noqa: BLE001 — never mask the real training error
            pass

    record = result["run_records"][0]
    curve = record["curve"]
    final_ram = _rss_mb() - baseline_ram
    temp = _nvidia_smi("temperature.gpu")
    temp = float(temp[0]) if temp else None

    print("\n[Result]")
    print(json.dumps({
        "device": record["environment"]["device"],
        "params": record["params"],
        "steps": STEPS,
        "resumed_from_step": record["resumed_from_step"],
        "train_loss_first": curve[0]["train_loss"] if curve else None,
        "train_loss_last": curve[-1]["train_loss"] if curve else None,
        "val_loss": record["val_loss"],
        "wall_clock_seconds": record["wall_clock_seconds"],
        "host_ram_growth_mb": round(final_ram, 1),
        "vram_peak_mb": record["environment"].get("cuda_memory_peak_mb"),
        "gpu_max_util_pct": sampler.max_util,
        "gpu_max_temp_c": sampler.max_temp,
        "gpu_temp_after_c": temp,
        "samples": sampler.samples,
        "registry_chain_valid": result["registry_chain_valid"],
    }, indent=2, sort_keys=True))
    print(f"\nRecords: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
