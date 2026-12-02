"""Mixture of Experts (MoE) feed-forward layer.

A top-k routed MoE block: each token is dispatched by a learned router to k of
n experts; each expert is a small MLP (same projection family as the dense
baseline). Only the selected experts compute per token, so active parameters
are a fraction of total parameters -- this is the defining MoE property and the
quantity that must be held constant in any matched-parameter ablation against a
dense baseline.

This is a research prototype for pilot-scale, synthetic-data experiments. It is
not evidence of a novel architecture until independently validated against
matched dense and MoE baselines at equal active FLOPs and optimizer steps.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoELayer(nn.Module):
    """Top-k routed mixture of experts over a per-token MLP.

    forward returns the combined expert output and a scalar load-balancing
    auxiliary loss. The router is applied per position, so the layer is causal
    whenever its input hidden states are causal.

    Args:
        d_model: model dimension.
        n_experts: total number of experts.
        top_k: number of experts each token is routed to (1 <= top_k <= n_experts).
        intermediate_mult: expert hidden-layer width as a multiple of d_model.
        eps: floor for expert usage fractions in the aux loss.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        top_k: int = 2,
        intermediate_mult: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model <= 0:
            raise ValueError("d_model must be a positive integer")
        if not isinstance(n_experts, int) or isinstance(n_experts, bool) or n_experts <= 0:
            raise ValueError("n_experts must be a positive integer")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1 or top_k > n_experts:
            raise ValueError("top_k must satisfy 1 <= top_k <= n_experts")
        if not isinstance(intermediate_mult, int) or isinstance(intermediate_mult, bool) or intermediate_mult <= 0:
            raise ValueError("intermediate_mult must be a positive integer")
        if not isinstance(eps, (int, float)) or isinstance(eps, bool) or not (0.0 < eps < 1.0):
            raise ValueError("eps must be a float in (0, 1)")

        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.intermediate_mult = intermediate_mult
        self.eps = eps
        self.intermediate = d_model * intermediate_mult

        # Router: maps each token position to a logit over experts.
        self.router_weight = nn.Parameter(torch.empty(n_experts, d_model))
        nn.init.normal_(self.router_weight, mean=0.0, std=0.02)

        # One MLP per expert, same projection family as the dense baseline MLP.
        self.experts = nn.ModuleList(
            nn.ModuleDict(
                {
                    "fc": nn.Linear(d_model, self.intermediate, bias=False),
                    "proj": nn.Linear(self.intermediate, d_model, bias=False),
                }
            )
            for _ in range(n_experts)
        )
        for expert in self.experts:
            nn.init.normal_(expert["fc"].weight, mean=0.0, std=0.02)
            nn.init.normal_(expert["proj"].weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route each token to top-k experts and combine their outputs.

        Args:
            x: input tensor shaped [batch, sequence, d_model].

        Returns:
            (output, aux_loss): output shaped [batch, sequence, d_model];
            aux_loss is a scalar load-balancing loss (lower = more uniform
            expert usage).
        """
        batch, steps, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"input d_model {d_model} != layer d_model {self.d_model}")
        if not x.is_floating_point():
            raise TypeError("x must be floating point")

        flat = x.reshape(batch * steps, d_model)
        total_tokens = flat.shape[0]

        # Router logits over experts: [total_tokens, n_experts]
        router_logits = F.linear(flat, self.router_weight)
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-k experts per token: values and indices [total_tokens, top_k]
        topk_values, topk_indices = torch.topk(router_logits, self.top_k, dim=-1)
        # Router weights renormalized over the selected experts: [total_tokens, top_k]
        topk_weights = F.softmax(topk_values, dim=-1)

        output = torch.zeros_like(flat)

        # Dispatch: for each expert, compute on the tokens routed to it and
        # scatter the weighted contribution back to those positions.
        for expert_id in range(self.n_experts):
            selected = (topk_indices == expert_id)  # [total_tokens, top_k]
            if not bool(selected.any()):
                continue
            token_pos, slot = selected.nonzero(as_tuple=True)
            tokens = flat[token_pos]  # [n_routed, d_model]
            expert_out = self.experts[expert_id]["proj"](
                F.gelu(self.experts[expert_id]["fc"](tokens))
            )
            weights = topk_weights[token_pos, slot].unsqueeze(-1)  # [n_routed, 1]
            output.index_add_(0, token_pos, weights * expert_out)

        output = output.reshape(batch, steps, d_model)

        # Load-balancing aux loss: encourage uniform expert usage.
        # f_e = fraction of tokens routed to expert e; P_e = mean router
        # probability mass on expert e. aux = n_experts * sum_e(f_e * P_e).
        routed_mask = (topk_indices.unsqueeze(-1) == torch.arange(
            self.n_experts, device=topk_indices.device
        ).view(1, 1, 1, -1)).any(dim=2)  # [total_tokens, top_k, n_experts] -> any over top_k
        # expert_usage_fraction[e] = fraction of tokens routed to expert e
        expert_usage_fraction = routed_mask.to(x.dtype).mean(dim=0)  # [n_experts]
        # expert_prob_mass[e] = mean router probability on expert e
        expert_prob_mass = router_probs.mean(dim=0)  # [n_experts]
        aux_loss = float(self.n_experts) * torch.sum(
            expert_usage_fraction * expert_prob_mass
        )

        return output, aux_loss

    def num_params(self) -> int:
        """Total parameters (router + all experts)."""
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Active parameters per token: router + top_k experts.

        This is the quantity to hold constant in a matched ablation against a
        dense baseline: only the router and the top_k selected experts compute
        for any given token.
        """
        router_params = self.router_weight.numel()
        one_expert_params = sum(p.numel() for p in self.experts[0].parameters())
        return router_params + self.top_k * one_expert_params
