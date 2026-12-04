"""Local, offline inference server implementing the versioned contract.

Wraps a decoder-style model (must expose ``.generate(idx, max_new_tokens,
temperature)`` and ``.forward(idx) -> (logits, loss)`` like
``lab.models.dense.DenseDecoder``) and serves ``InferenceRequest`` /
``InferenceResponse`` per the ``SCHEMA_VERSION`` contract.

The server is in-memory and offline: it performs no network I/O, downloads no
weights, and is fully deterministic for fixed model weights, prompt, and
sampling settings. Suitable for unit-testing a deployment contract without a
deployment target.

Emits EN-4 observability events and records inference metrics when a
``lab.telemetry.Telemetry`` instance is supplied.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, Optional

import torch

from lab.deployment.contract import InferenceRequest, InferenceResponse, SCHEMA_VERSION
from lab.telemetry import Telemetry, record_event, timed


class ContractVersionError(ValueError):
    """Raised when a request targets an unsupported contract version."""


class LocalInferenceServer:
    """Deterministic, offline inference server for a single model.

    Args:
        model: a decoder-style model with ``.generate`` and ``.forward``.
        schema_version: contract version this server serves; requests with any
            other ``version`` are rejected.
    """

    def __init__(self, model: Any, schema_version: str = SCHEMA_VERSION) -> None:
        if not isinstance(schema_version, str) or not schema_version:
            raise ValueError("schema_version must be a non-empty string")
        self.model = model
        self.schema_version = schema_version
        self.model.eval()
        self.telemetry: Optional[Telemetry] = None
        self._requests_total = 0
        self._failures_total = 0
        self._init_seconds: Optional[float] = None

    def set_telemetry(self, telemetry: Optional[Telemetry]) -> None:
        """Attach an optional telemetry emitter for inference observability."""
        self.telemetry = telemetry

    def predict(self, request: InferenceRequest) -> InferenceResponse:
        """Run one deterministic inference request and return the response.

        Rejects requests whose ``version`` does not match the server's
        ``schema_version`` (a breaking contract change must be explicitly
        adopted by the client).

        Emits ``lab.deployment.request.*`` events and records request/latency/
        token metrics when telemetry is attached.
        """
        self._requests_total += 1
        start = time.perf_counter()

        record_event(
            self.telemetry,
            "lab.deployment.request.start",
            fields={
                "model_id": request.model_id,
                "prompt_len": len(request.prompt_ids),
                "max_new_tokens": request.max_new_tokens,
                "version": request.version,
            },
        )

        if request.version != self.schema_version:
            self._failures_total += 1
            record_event(
                self.telemetry,
                "lab.deployment.request.failure",
                fields={
                    "model_id": request.model_id,
                    "reason": "version_mismatch",
                    "request_version": request.version,
                    "schema_version": self.schema_version,
                },
                error_code="ERR_CONTRACT_VERSION_MISMATCH",
            )
            raise ContractVersionError(
                f"request version {request.version!r} does not match server "
                f"schema version {self.schema_version!r}; regenerate the client "
                "request against the current contract"
            )

        prompt_ids = list(request.prompt_ids)
        idx = torch.tensor([prompt_ids], dtype=torch.long)

        with torch.no_grad():
            with timed(self.telemetry, "lab.deployment.generate"):
                generated = self.model.generate(
                    idx, max_new_tokens=int(request.max_new_tokens), temperature=float(request.temperature)
                )
                completion_ids = generated[0][len(prompt_ids):].tolist()

                # Hash the final-position logits so the response fingerprint moves
                # with any change in weights or the generation path.
                logits, _ = self.model(generated)
                final_logits = logits[0, -1, :].detach().cpu().contiguous()
                logits_sha256 = _hash_tensor(final_logits)

        elapsed = time.perf_counter() - start
        record_event(
            self.telemetry,
            "lab.deployment.request.end",
            fields={
                "model_id": request.model_id,
                "prompt_len": len(prompt_ids),
                "generated_len": len(completion_ids),
                "elapsed_seconds": round(elapsed, 6),
                "version": request.version,
            },
        )

        return InferenceResponse(
            model_id=request.model_id,
            prompt_len=len(prompt_ids),
            generated_len=len(completion_ids),
            completion_ids=completion_ids,
            logits_sha256=logits_sha256,
            version=request.version,
            schema_version=self.schema_version,
        )


def _hash_tensor(tensor: torch.Tensor) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode("utf-8"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
