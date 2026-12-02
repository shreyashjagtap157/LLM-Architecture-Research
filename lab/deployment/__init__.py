"""Deployment layer for the LLM Architecture Laboratory.

Provides a versioned, offline inference API contract
(``lab.deployment.contract``) and a deterministic local server
(``lab.deployment.server``) for testing deployment contracts without a
deployment target. All inputs are synthetic token ids; no downloads, no
network, no global installs.
"""

from __future__ import annotations

from lab.deployment.contract import (
    SCHEMA_VERSION,
    InferenceRequest,
    InferenceResponse,
    contract_field_names,
)
from lab.deployment.server import ContractVersionError, LocalInferenceServer

__all__ = [
    "SCHEMA_VERSION",
    "InferenceRequest",
    "InferenceResponse",
    "contract_field_names",
    "ContractVersionError",
    "LocalInferenceServer",
]
