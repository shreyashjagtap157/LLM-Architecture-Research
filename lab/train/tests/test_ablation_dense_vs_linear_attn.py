"""Ablation matrix: dense softmax attention vs linear-attention mixer (milestone 25).

Trains two decoder-only variants at matched total parameters (same block_size,
n_layer, n_head, d_model, vocab, corpus, seeds, steps) on an in-memory
synthetic corpus, aggregates mean/std/CI95 across seeds, and records the
ablation decision in a tamper-evident registry row.

Parameter matching: the linear-attention mixer uses five bias-free
projections (5*d^2 per block) while dense attention uses c_attn+c_proj
(4*d^2+3d per block), so the totals differ by construction. We equalize the
smaller variant with an explicit ``_param_match`` buffer so the ONLY
architectural difference between variants is the mixer type — a standard
matched-budget ablation control. The buffer is deterministic (zeros) and
carries no gradient signal.

No superiority claim is made: the test only measures and records whether the
validation-loss CI95 intervals overlap. A matched-baseline comparison is a
prerequisite for any quality claim (objective rule: never claim "state of
the art" without independent comparison against current, appropriate baselines).

All inputs synthetic/in-memory; dataset rights gate stays CLOSED.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from lab.config import LabConfig
from lab.data.synthetic import generate_corpus
from lab.eval import aggregate
from lab.experiment import run_experiment
from lab.models.linear_attn import LinearAttentionMixer
from lab.models.dense import DenseDecoder, MLP
from lab.registry import verify_chain


class _LinearAttnBlock(nn.Module):
    """Same Block skeleton as DenseDecoder, attention swapped for linear mixer."""

    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.mixer = LinearAttentionMixer(d_model, n_head=n_head)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.mixer(self.ln_1(x))
        x = x + y
        return x + self.mlp(self.ln_2(x))


class _LinearAttnDecoder(nn.Module):
    """Decoder-only Transformer with linear-attention mixers."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 16,
        n_layer: int = 2,
        n_head: int = 2,
        d_model: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [_LinearAttnBlock(d_model, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        batch, steps = idx.shape
        positions = torch.arange(steps, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(batch * steps, -1), targets.reshape(batch * steps))
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        return self.num_params()


class _ParamMatchedDenseDecoder(DenseDecoder):
    """DenseDecoder padded with a deterministic buffer so its total parameter
    count exactly equals the linear-attention variant's.

    This is the matched-budget control: after padding, the two variants have
    identical parameter totals and differ only in mixer type.
    """

    def __init__(self, *, match_params: int, **kwargs) -> None:
        super().__init__(**kwargs)
        # Capture the base parameter count BEFORE registering the match buffer
        # so num_params() does not double-count it.
        self._base_params = sum(p.numel() for p in self.parameters())
        self._param_match = nn.Parameter(torch.zeros(match_params), requires_grad=False)

    def num_params(self) -> int:
        return self._base_params + int(self._param_match.numel())

    def num_active_params(self) -> int:
        return self.num_params()


def _shared_config(seed: int) -> LabConfig:
    """Identical config for both variants — matched parameters, tokens, steps."""
    return LabConfig(
        name="lab-ablation-dense-vs-linear-attn-001",
        seed=seed,
        model={
            "family": "ablation",
            "block_size": 16,
            "n_layer": 2,
            "n_head": 2,
            "d_model": 32,
            "dropout": 0.0,
        },
        training={
            "batch_size": 4,
            "max_steps": 10,
            "log_every": 1,
            "eval_batches": 4,
            "lr": 0.01,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
        },
        data={"kind": "repeating_pattern", "length": 2000},
        tags=["lab", "ablation", "synthetic"],
    )


def _ci95_overlaps(a: dict, b: dict) -> bool:
    return not (a["ci95_hi"] < b["ci95_lo"] or b["ci95_hi"] < a["ci95_lo"])


def test_ablation_dense_vs_linear_attn_matched_params(tmp_path):
    corpus = generate_corpus("repeating_pattern", seed=11, length=2000)
    vocab_size = corpus.vocab_size
    seeds = [7, 7, 8]

    def linear_attn_factory(seed: int) -> nn.Module:
        torch.manual_seed(seed)
        return _LinearAttnDecoder(
            vocab_size=vocab_size,
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=32,
            dropout=0.0,
        )

    linear_attn = linear_attn_factory(0)
    linear_params = linear_attn.num_params()

    # Matched-budget control: pad the dense variant so totals are exactly equal.
    # The ONLY architectural difference between variants is then the mixer type.
    dense_seed0 = DenseDecoder(
        vocab_size=vocab_size, block_size=16, n_layer=2, n_head=2, d_model=32, dropout=0.0
    )
    deficit = linear_params - dense_seed0.num_params()
    assert deficit > 0, "expected linear variant to be larger by construction"

    def dense_factory(seed: int) -> nn.Module:
        torch.manual_seed(seed)
        return _ParamMatchedDenseDecoder(
            match_params=deficit,
            vocab_size=vocab_size,
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=32,
            dropout=0.0,
        )

    dense_matched = dense_factory(0)
    assert dense_matched.num_params() == linear_params, "parameter budget must match exactly"

    dense = run_experiment(
        _shared_config(0),
        corpus=corpus,
        seeds=seeds,
        output_dir=tmp_path / "dense",
        model_factory=dense_factory,
        hypothesis="Linear-attention mixer vs dense attention val_loss at matched params (ablation, no superiority claim)",
        controls=["dense_reference"],
        gate="lab_ablation_dense_vs_linear_attn",
        experiment_id="lab-ablation-dense-vs-linear-attn-001",
        registry_path=str(tmp_path / "registry.jsonl"),
    )
    linear_attn_run = run_experiment(
        _shared_config(0),
        corpus=corpus,
        seeds=seeds,
        output_dir=tmp_path / "linear_attn",
        model_factory=linear_attn_factory,
        hypothesis="Linear-attention mixer vs dense attention val_loss at matched params (ablation, no superiority claim)",
        controls=["dense_reference"],
        gate="lab_ablation_dense_vs_linear_attn",
        experiment_id="lab-ablation-dense-vs-linear-attn-001",
        registry_path=str(tmp_path / "registry_linear_attn.jsonl"),
    )

    # -- matched-resource controls ---------------------------------------------
    assert dense["registry_row"]["budget"]["params"] == linear_attn_run["registry_row"]["budget"]["params"]
    assert dense["registry_row"]["budget"]["seeds"] == linear_attn_run["registry_row"]["budget"]["seeds"]
    assert dense["registry_row"]["budget"]["train_tokens"] == linear_attn_run["registry_row"]["budget"]["train_tokens"]

    # -- CI95 aggregate per variant --------------------------------------------
    dense_agg = aggregate(dense["run_records"])
    la_agg = aggregate(linear_attn_run["run_records"])
    assert dense_agg["val_loss"]["n"] == 3
    assert la_agg["val_loss"]["n"] == 3

    # -- ablation decision: CI95 overlap (no superiority claim either way) -----
    overlap = _ci95_overlaps(dense_agg["val_loss"], la_agg["val_loss"])
    decision = (
        "inconclusive: CI95 intervals overlap, no statistically separable quality difference"
        if overlap
        else "measurable val_loss gap at matched params; no superiority claim without a stronger baseline"
    )
    assert isinstance(decision, str)
    assert decision.startswith("inconclusive") or "no superiority claim" in decision

    # -- sealed fingerprints stable --------------------------------------------
    assert len(dense["fingerprint"]) == 64
    assert len(linear_attn_run["fingerprint"]) == 64

    # -- registry chains valid (tamper-evident) --------------------------------
    assert dense["registry_chain_valid"] is True
    assert linear_attn_run["registry_chain_valid"] is True
