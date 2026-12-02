"""Post-training / alignment primitives for the lab.

CPU-local, deterministic, synthetic-only. No network, no GPU, no global
installs. Provides SFT (supervised fine-tuning), DPO (direct preference
optimization) and KL-regularized reward training on synthetic instruction /
preference pairs, plus reward-model-free baselines (best-of-N / rejection
sampling). Every run is reproducible: same config + seed -> same result.
"""

from __future__ import annotations

from lab.alignment.sft import sft_train_step, sft_train_run
from lab.alignment.dpo import dpo_train_step, dpo_train_run
from lab.alignment.kl import kl_regularized_train_step
from lab.alignment.baseline import best_of_n

__all__ = [
    "sft_train_step",
    "sft_train_run",
    "dpo_train_step",
    "dpo_train_run",
    "kl_regularized_train_step",
    "best_of_n",
]
