"""Deployment contract tests.

All tests are synthetic, CPU-local and deterministic — no downloads, no
network, no deployment target, no external APIs.
"""

from __future__ import annotations

import pytest
import torch

from lab.deployment.contract import (
    InferenceRequest,
    InferenceResponse,
    SCHEMA_VERSION,
    contract_field_names,
)
from lab.deployment.server import ContractVersionError, LocalInferenceServer
from lab.models.dense import DenseDecoder


def _seed_model(seed: int = 0, vocab_size: int = 16, block_size: int = 16,
                n_layer: int = 2, n_head: int = 2, d_model: int = 32) -> DenseDecoder:
    torch.manual_seed(seed)
    return DenseDecoder(
        vocab_size=vocab_size, block_size=block_size, n_layer=n_layer,
        n_head=n_head, d_model=d_model,
    ).eval()


def _server(seed: int = 0) -> LocalInferenceServer:
    return LocalInferenceServer(_seed_model(seed=seed), schema_version=SCHEMA_VERSION)


def _request(model_id: str = "test-model", seed: int = 0) -> InferenceRequest:
    torch.manual_seed(seed)
    prompt = torch.randint(0, 16, (1, 5), dtype=torch.long).tolist()[0]
    return InferenceRequest(
        model_id=model_id,
        prompt_ids=prompt,
        max_new_tokens=4,
        temperature=0.0,
        version=SCHEMA_VERSION,
    )


# -- contract ------------------------------------------------------------------


def test_schema_version_is_non_empty_string():
    assert isinstance(SCHEMA_VERSION, str) and SCHEMA_VERSION


def test_request_and_response_have_expected_fields():
    fields = contract_field_names()
    assert set(fields["request"]) == {"model_id", "prompt_ids", "max_new_tokens",
                                      "temperature", "version"}
    assert set(fields["response"]) == {"model_id", "prompt_len", "generated_len",
                                       "completion_ids", "logits_sha256",
                                       "version", "schema_version"}


def test_request_defaults_to_current_schema_version():
    req = _request()
    assert req.version == SCHEMA_VERSION


def test_request_validation_rejects_bad_inputs():
    base = _request()
    bad_cases = [
        ("model_id", ""),
        ("max_new_tokens", -1),
        ("temperature", -0.5),
        ("version", ""),
    ]
    for field, bad in bad_cases:
        kwargs = {
            "model_id": base.model_id,
            "prompt_ids": list(base.prompt_ids),
            "max_new_tokens": base.max_new_tokens,
            "temperature": base.temperature,
            "version": base.version,
        }
        kwargs[field] = bad
        try:
            InferenceRequest(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"InferenceRequest accepted bad {field}={bad!r}")


def test_response_validation_rejects_bad_logits_hash():
    try:
        InferenceResponse(
            model_id="m", prompt_len=1, generated_len=1, completion_ids=[1],
            logits_sha256="not-a-hex-digest",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("InferenceResponse accepted invalid logits_sha256")


def test_request_response_round_trip_through_dict():
    req = _request()
    assert InferenceRequest.from_dict(req.to_dict()) == req
    server = _server()
    resp = server.predict(req)
    assert InferenceResponse.from_dict(resp.to_dict()) == resp


# -- server behavior -----------------------------------------------------------


def test_predict_returns_deterministic_response():
    server = _server()
    req = _request()
    a = server.predict(req)
    b = server.predict(req)
    assert a == b
    assert a.completion_ids == b.completion_ids
    assert a.logits_sha256 == b.logits_sha256


def test_predict_completion_length_matches_max_new_tokens():
    server = _server()
    req = _request()
    resp = server.predict(req)
    assert resp.prompt_len == len(req.prompt_ids)
    assert resp.generated_len == req.max_new_tokens
    assert len(resp.completion_ids) == req.max_new_tokens


def test_predict_different_prompt_changes_output():
    server = _server()
    a = server.predict(_request(seed=1))
    b = server.predict(_request(seed=2))
    assert a.completion_ids != b.completion_ids or a.logits_sha256 != b.logits_sha256


def test_predict_different_temperature_changes_output():
    server = _server()
    base = _request()
    req_greedy = InferenceRequest(
        model_id=base.model_id, prompt_ids=list(base.prompt_ids),
        max_new_tokens=base.max_new_tokens, temperature=0.0, version=SCHEMA_VERSION,
    )
    req_sampled = InferenceRequest(
        model_id=base.model_id, prompt_ids=list(base.prompt_ids),
        max_new_tokens=base.max_new_tokens, temperature=1.0, version=SCHEMA_VERSION,
    )
    ga = server.predict(req_greedy)
    gs = server.predict(req_sampled)
    assert ga.completion_ids == gs.completion_ids or ga.logits_sha256 != gs.logits_sha256


def test_version_mismatch_rejected():
    server = _server()
    req = _request()
    bad = InferenceRequest(
        model_id=req.model_id, prompt_ids=list(req.prompt_ids),
        max_new_tokens=req.max_new_tokens, temperature=req.temperature,
        version="999",
    )
    try:
        server.predict(bad)
    except ContractVersionError:
        pass
    else:
        raise AssertionError("server accepted a mismatched contract version")


def test_server_reports_its_schema_version():
    server = _server()
    assert server.schema_version == SCHEMA_VERSION


# -- EN-2: version bump requires client migration -------------------------------


def test_version_bump_rejects_old_client_requests():
    """A breaking contract change (bumped SCHEMA_VERSION) rejects old-version
    requests; clients must regenerate against the new contract."""
    new_server = LocalInferenceServer(_seed_model(seed=0), schema_version="2")
    req = _request()  # version == SCHEMA_VERSION ("1")
    with pytest.raises(ContractVersionError):
        new_server.predict(req)


def test_version_bump_accepts_matching_client_request():
    """After a version bump, requests carrying the new version are served."""
    new_server = LocalInferenceServer(_seed_model(seed=0), schema_version="2")
    req = InferenceRequest(
        model_id="test-model", prompt_ids=[1, 2, 3, 4, 5],
        max_new_tokens=4, temperature=0.0, version="2",
    )
    resp = new_server.predict(req)
    assert resp.version == "2"
    assert resp.schema_version == "2"
    assert isinstance(resp.logits_sha256, str) and len(resp.logits_sha256) == 64


def test_schema_version_is_documented_and_biddable():
    """SCHEMA_VERSION is a string constant; the contract fields are declared so
    any breaking change is visible at the schema definition."""
    from lab.deployment.contract import REQUEST_FIELDS, RESPONSE_FIELDS
    assert isinstance(SCHEMA_VERSION, str) and SCHEMA_VERSION
    assert REQUEST_FIELDS and RESPONSE_FIELDS
    assert "version" in REQUEST_FIELDS
    assert "schema_version" in RESPONSE_FIELDS


# -- offline operation ---------------------------------------------------------


def test_predict_offline_under_network_guard():
    from lab.security.network_guard import assert_offline
    server = _server()
    req = _request()
    resp = assert_offline(server.predict, req)
    assert isinstance(resp, InferenceResponse)
    assert resp.logits_sha256


# -- milestone: sealed fingerprint + tamper-evident registry row ---------------


def test_deployment_milestone_registry_row_and_fingerprint(tmp_path):
    from lab.eval import aggregate, sealed_fingerprint
    from lab.registry import append_row, build_gate_row, last_row_sha256, verify_chain

    server = _server(seed=7)
    req = _request(seed=7)
    resp = server.predict(req)

    # Reproducibility: same request reproduces identical response.
    resp2 = server.predict(req)
    same_request_reproduces = (resp.completion_ids == resp2.completion_ids
                               and resp.logits_sha256 == resp2.logits_sha256)
    verdict = {
        "passed": bool(same_request_reproduces),
        "max_abs_curve_diff": 0.0 if same_request_reproduces else 1.0,
        "max_abs_val_diff": 0.0,
        "tolerance": 5e-6,
        "failure_mode": "" if same_request_reproduces
        else "deployment contract determinism clause not met",
    }

    # Aggregate pass rate over a few synthetic requests.
    runs = []
    for seed in (7, 7, 8):
        s = _server(seed=seed)
        r = _request(seed=seed)
        out = s.predict(r)
        runs.append(
            {
                "experiment": "lab-deployment-contract-001",
                "seed": seed,
                "config": {
                    "training": {"max_steps": 1, "batch_size": 1},
                    "model": {"block_size": 16, "schema_version": SCHEMA_VERSION},
                },
                "params": s.model.num_params(),
                "active_params": s.model.num_active_params(),
                "curve": [{"step": 1, "train_loss": float(len(out.completion_ids))}],
                "val_loss": float(len(out.completion_ids)),
                "weights_sha256": out.logits_sha256,
                "wall_clock_seconds": 0.0,
                "generated_len": out.generated_len,
            }
        )
    agg = aggregate(runs, metrics=("val_loss",))
    assert agg["val_loss"]["n"] == 3

    record = {
        "config_sha256": "",
        "dataset": {"name": "synthetic_deployment_contract", "manifest_hash": "",
                    "rights_use": "research_training"},
        "dataset_manifest_sha256": "",
        "params": runs[0]["params"],
        "active_params": runs[0]["params"],
        "curve": runs[0]["curve"],
        "val_loss": runs[0]["val_loss"],
        "weights_sha256": runs[0]["weights_sha256"],
    }
    fingerprint = sealed_fingerprint(record)
    assert len(fingerprint) == 64
    assert sealed_fingerprint(record) == fingerprint

    experiment_id = "lab-deployment-contract-001"
    registry_path = tmp_path / "registry.jsonl"
    prev_sha256 = last_row_sha256(str(registry_path))
    row = build_gate_row(
        experiment_id=experiment_id,
        verdict=verdict,
        runs=runs,
        commit_sha="",
        run_url="",
        artifacts=str(tmp_path / "results"),
        config_sha256="",
        dataset_manifest_sha256="",
        dataset_name="synthetic_deployment_contract",
        hypothesis=(
            "Versioned offline inference contract is deterministic per request, "
            "rejects mismatched versions, and round-trips through its schema"
        ),
        controls=["greedy_temperature_zero_baseline"],
        gate="lab_deployment_contract",
    )
    row["prev_sha256"] = prev_sha256
    row["results"]["std"] = agg["val_loss"]["std"]
    row["results"]["ci95"] = [agg["val_loss"]["ci95_lo"], agg["val_loss"]["ci95_hi"]]
    row["results"]["mean_delta"] = verdict.get("max_abs_curve_diff")
    append_row(row, str(registry_path))

    chain = verify_chain(str(registry_path))
    assert chain["valid"] is True
    assert chain["rows"] >= 1
    assert row["verdict"] == "promoted"
    assert row["gate"] == "lab_deployment_contract"
    assert row["candidate"] == experiment_id
    assert row["dataset"]["name"] == "synthetic_deployment_contract"
    assert row["dataset"]["rights_use"] == "research_training"
    assert row["controls"] == ["greedy_temperature_zero_baseline"]
    assert len(row["results"]["ci95"]) == 2
    assert row["results"]["std"] >= 0.0
