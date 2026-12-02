"""Versioned inference API contract for the laboratory deployment layer.

Defines a deterministic, offline request/response contract for model inference
plus a schema version. Any breaking change to the request or response shape
requires a bump of ``SCHEMA_VERSION``; old-version requests must be rejected by
the server so a deployment can never silently serve a mismatched contract.

This is a local, in-memory contract layer — there is no deployment target and
no network I/O. It supports GRADES.md EN-2 (a versioned inference API with a
documented, tested contract; breaking changes require a version bump).

All inputs are synthetic token ids; no dataset is downloaded or materialized.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, List

# Contract schema version. Bump on any breaking change to InferenceRequest or
# InferenceResponse (added/removed/renamed field, changed field type, changed
# serialization). Non-breaking additions are backward compatible and do not
# require a bump, but every request must carry the version it was built against
# and the server must reject mismatched versions.
SCHEMA_VERSION = "1"

REQUEST_FIELDS = ("model_id", "prompt_ids", "max_new_tokens", "temperature", "version")
RESPONSE_FIELDS = (
    "model_id",
    "prompt_len",
    "generated_len",
    "completion_ids",
    "logits_sha256",
    "version",
    "schema_version",
)


def _as_int_list(value: Any, field: str) -> List[int]:
    if not isinstance(value, list) or not all(isinstance(v, int) for v in value):
        raise ValueError(f"{field} must be a list of ints")
    return list(value)


@dataclass(frozen=True)
class InferenceRequest:
    """A single inference request.

    ``version`` records the schema version the client built against. The server
    rejects any request whose ``version`` does not match its own
    ``SCHEMA_VERSION``.
    """

    model_id: str
    prompt_ids: List[int]
    max_new_tokens: int
    temperature: float
    version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be a non-empty string")
        object.__setattr__(self, "prompt_ids", _as_int_list(self.prompt_ids, "prompt_ids"))
        if not isinstance(self.max_new_tokens, int) or isinstance(self.max_new_tokens, bool) or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative int")
        if not isinstance(self.temperature, (int, float)) or isinstance(self.temperature, bool) or self.temperature < 0.0:
            raise ValueError("temperature must be a non-negative float")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("version must be a non-empty string")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "prompt_ids": list(self.prompt_ids),
            "max_new_tokens": int(self.max_new_tokens),
            "temperature": float(self.temperature),
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InferenceRequest":
        return cls(
            model_id=data["model_id"],
            prompt_ids=data["prompt_ids"],
            max_new_tokens=int(data["max_new_tokens"]),
            temperature=float(data["temperature"]),
            version=data.get("version", SCHEMA_VERSION),
        )


@dataclass(frozen=True)
class InferenceResponse:
    """A single inference response.

    ``logits_sha256`` is a hash of the final-position logits so any change in
    the model weights or generation path moves the response fingerprint.
    """

    model_id: str
    prompt_len: int
    generated_len: int
    completion_ids: List[int]
    logits_sha256: str
    version: str = SCHEMA_VERSION
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be a non-empty string")
        object.__setattr__(self, "prompt_len", int(self.prompt_len))
        object.__setattr__(self, "generated_len", int(self.generated_len))
        object.__setattr__(self, "completion_ids", _as_int_list(self.completion_ids, "completion_ids"))
        if not isinstance(self.logits_sha256, str) or len(self.logits_sha256) != 64:
            raise ValueError("logits_sha256 must be a 64-char hex digest")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("version must be a non-empty string")
        if not isinstance(self.schema_version, str) or not self.schema_version:
            raise ValueError("schema_version must be a non-empty string")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "prompt_len": int(self.prompt_len),
            "generated_len": int(self.generated_len),
            "completion_ids": list(self.completion_ids),
            "logits_sha256": self.logits_sha256,
            "version": self.version,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InferenceResponse":
        return cls(
            model_id=data["model_id"],
            prompt_len=int(data["prompt_len"]),
            generated_len=int(data["generated_len"]),
            completion_ids=data["completion_ids"],
            logits_sha256=data["logits_sha256"],
            version=data.get("version", SCHEMA_VERSION),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )


def contract_field_names() -> Dict[str, List[str]]:
    """Return the current request and response field names (for schema tests)."""
    return {"request": list(REQUEST_FIELDS), "response": list(RESPONSE_FIELDS)}
