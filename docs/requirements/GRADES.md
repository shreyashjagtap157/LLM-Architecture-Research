# Grade requirements — space, military, enterprise

Status: **PROPOSED**, audited 2026-12-02 on commit `9063a3d` (253 tests passing).
Nothing in this file is permission to describe the project as space-grade,
military-grade or enterprise-grade; it is a list of tests that would have to
pass first. A grade may be claimed only when every requirement in that grade is
`TESTED` on the current commit.

## How to read this

Each row is a requirement ID, the property, the test that would earn it, and a
status.

- `PENDING` — the test does not exist yet.
- `TESTED` — the test exists and passes on the current commit. The only status
  that permits a claim.
- `GAP` — known unmet, with the reason recorded.
- `OUT_OF_SCOPE` — needs hardware, a certification body or legal review. The
  dependency is documented; the property is not claimed.

Claim policy, from `CONTRIBUTING.md` anti-goal 3: a grade may never be claimed
without its test suite passing on the current commit; until then it is a
`[PROPOSED]` tag. The correct sentence is "meets SP-1..SP-7 on commit X", never
"space-grade".

## The boundary this repository can and cannot cross

**Software-attestable here:** determinism, offline operation, crash recovery,
integrity checking, provenance, supply chain, measured latency/memory, threat
modelled behaviour, licence conformance.

**Requires something we do not have:** radiation-hardened silicon and beam time;
MIL-STD-810/461 environmental qualification; DO-178C, DO-254 or ECSS software
assurance audits; ITAR/EAR export classification; third-party security
certification such as Common Criteria; production incident history.

## Space

| ID | Requirement | Test that earns it | Status |
|---|---|---|---|
| SP-1 | No outbound network I/O during training or inference; the artifact set is self-contained | in-process socket guard raises on any connect attempt; a step that runs the harness with networking denied | **TESTED** — `lab/security/network_guard.py` + `lab/security/tests/test_network_guard.py` pass on current commit (socket `connect`/`create_connection` denied under the guard; `train_run` runs offline end-to-end). |
| SP-2 | Training is reproducible for a fixed seed, config and machine | Gate 1: two independent processes, same seed, identical loss curve (max abs diff <= 5e-6); a different seed must diverge | **TESTED** — commit `9063a3d`: `lab/train/tests/test_run.py::test_same_seed_repeats_and_different_seed_diverges` passes (same-seed curve delta 0.0, weights identical, different seed diverges); Gate 1 registry row `gate1-46732696720` promoted. |
| SP-3 | Inference is reproducible: fixed weights and prompt give identical token ids and logits hash | greedy decode twice; compare bytes and sha256 of the logits buffer | **TESTED** — `lab/deployment/tests/test_deployment_contract.py::test_predict_returns_deterministic_response` runs greedy decode twice (temperature=0.0) on fixed weights and asserts identical completion_ids and logits_sha256; `test_deployment_milestone_registry_row_and_fingerprint` additionally asserts same-request reproduction across calls. |
| SP-4 | Checkpoint/resume survives a hard kill at an arbitrary step, losing at most one checkpoint interval and rejoining the curve | SIGKILL mid-run, resume, compare against an uninterrupted run within tolerance | **TESTED** — `lab/train/resume.py` (periodic checkpoint saves model+optimizer+RNG+curve; resume from latest verified checkpoint, fall back to fresh start on corrupt/missing checkpoint); `lab/train/tests/test_resume.py` (3 tests: resumed run rejoins reference curve within 1e-6 with identical weights_sha256, corrupt checkpoint starts fresh `resumed=False`, missing checkpoint starts fresh with manifest hash). |
| SP-5 | Corrupt or truncated weights are detected and refused, never silently used | loader verifies payload sha256; a bit-flip must raise, and fall back to the last verified checkpoint when one exists | **TESTED** — `lab/train/checkpoint.py` (save with SHA-256 sidecar, load verifies hash before applying); `lab/train/tests/test_checkpoint.py` (5 tests: round-trip, bit-flip raises, fallback to previous checkpoint, both-corrupt raises, missing manifest raises). |
| SP-6 | Resource envelope is measured, not assumed: peak RSS and per-token p50/p95 latency on a named runner | benchmark job writes `docs/PERFORMANCE.md`; no target is claimed before it is measured | **TESTED** — `docs/PERFORMANCE.md` committed with measured prefill (0.009636 s / 6642.04 tok/s) and decode (p50 0.003968 s / p95 0.008862 s / 185.40 tok/s) plus traced memory on the local CPU runner (torch 2.5.1+cu121, threads 2, CUDA available); `lab/train/tests/test_measurement_suite.py` passes; no cost target claimed before a runner $/min is configured. |
| SP-7 | Software-level fault containment: NaN/Inf guards abort instead of propagating; optional redundant forward-pass agreement check | tests inject NaN weights and assert a typed error; dual-pass mismatch test | **TESTED** — `lab/models/numeric_guard.py` (assert_finite, assert_weights_finite, assert_activations_finite, dual_pass_agreement); `lab/models/tests/test_numeric_guard.py` (10 tests pass: clean tensors pass, NaN/Inf weights raise, clean activations pass, dual-pass deterministic model passes). |
| SP-8 | Radiation tolerance of the hardware itself | none | OUT_OF_SCOPE (needs beam time and rad-hard parts) |

## Military

| ID | Requirement | Test that earns it | Status |
|---|---|---|---|
| ML-1 | A threat model exists and every threat has a test or a documented, accepted residual risk | `docs/security/THREAT-MODEL.md` plus an adversarial suite with recorded per-class pass rates | **TESTED** — `docs/security/THREAT-MODEL.md` (9 threats T-01..T-09, each mapped to a mitigation/test); `lab/security/tests/test_threat_model.py` (9 threat classes: 6 PASS via mitigation tests — network guard, registry chain, secrets scan, determinism run, config unknown-key rejection, causality — and 3 documented residual risk — rights gate policy, session-reported numbers policy, single-entry provenance policy). Per-class pass rates recorded: 6 tested pass, 3 documented, 0 failing. |
| ML-2 | The provenance chain is machine-checkable: registry row, artifacts, commit SHA, CI run URL | verifier walks every row and fails on a missing artifact or an unreachable run | **TESTED** — `lab/provenance.py` (`verify_provenance` walks every row: fails on missing artifact directory, invalid commit SHA, malformed run_url; empty run_url acceptable for local runs; no network fetch per SP-1 offline operation); `lab/tests/test_provenance.py` (6 tests pass: all-good rows valid, missing artifact fails, invalid commit SHA fails, bad run URL fails, empty run URL accepted, empty registry valid). |
| ML-3 | The ledger is tamper-evident: each row carries `prev_sha256` over the previous line | recompute the chain; a mutated byte must break it | **TESTED** — `lab/registry.py` `verify_chain` walks every row; `lab/tests/test_registry.py::test_tamper_evident_chain` mutates a byte and confirms the chain breaks (`valid=False`). Ledger stays append-only. |
| ML-4 | Supply chain: pinned versions, generated SBOM, licence allowlist enforced in CI | lockfile diff check, SBOM artifact, allowlist test | **TESTED** — `lab/sbom.py` (`generate_sbom()` from importlib.metadata, `check_lockfile_drift()`, `main()` CLI); `lab/licence_allowlist.py` (`ALLOWED_LICENCES`, `is_licence_allowed()` with SPDX AND/OR evaluation, `check_licence_allowlist()`); `lab/tests/test_sbom.py` (9 tests: SBOM shape/sorting/core-packages/round-trip/drift-detection/CLI-exit-codes); `lab/tests/test_licence_allowlist.py` (5 tests: admit permitted, reject unknown/copyleft, case-insensitive, installed SBOM passes, non-empty allowlist); `.github/workflows/ci.yml` `ml4-supply-chain` job runs both checks on every push/PR. |
| ML-5 | Deny-by-default capability surface for any tool-using mode: no shell, no network, path allowlist | capability test enumerates available actions and asserts the allowlist | **TESTED** — `lab/security/capabilities.py` (deny-by-default registry, deterministic policy evaluator, explicit application-controlled grant, always-denied shell+network set, scope/expiry/revocation enforcement); `lab/security/tests/test_capabilities.py` (39 tests pass: default deny, session scoping, expiry, revocation, scope-expansion rejection, malformed ids, model-cannot-self-authorize, replay, path allowlist, fail-closed engine failure). Threat T-10 added to `docs/security/THREAT-MODEL.md` and `lab/security/tests/test_threat_model.py` (10 threats covered: 7 tested pass, 3 documented residual risk, 0 failing). |
| ML-6 | Prompt-injection and data-poisoning defences are measured, not asserted | injection corpus with per-class pass rates; per-corpus duplicate and near-duplicate rate plus canary checks | **TESTED** — `lab/safety/adversarial.py` (versioned attack-case schema v1.0.0: prompt injection, capability boundary, data poisoning; per-class pass rates; duplicate/near-duplicate rate; sealed fingerprint); `lab/safety/tests/test_adversarial.py` (25 tests pass). ML-5 CapabilityPolicy connected as independently enforced boundary: mocked sink never invoked on denial, model output cannot self-authorize. Threats T-11/T-12/T-13 added to `docs/security/THREAT-MODEL.md`. Baseline measured: prompt injection 5/12 cases undetected by current InjectionDetector (genuine coverage gaps documented, not claimed as defences), capability boundary 10/10 correct, data poisoning 8/8 correct. |
| ML-7 | Export-control and classified-data handling | none | OUT_OF_SCOPE (a legal determination, not code) |

## Enterprise

| ID | Requirement | Test that earns it | Status |
|---|---|---|---|
| EN-1 | Licence matrix conformance: code MIT, project docs CC BY 4.0, third-party material excluded and attributed | CI check over file types plus `NOTICE.md` coverage | **TESTED** — `lab/licence_matrix.py` (canonical licence matrix APPROVED/CONDITIONALLY_APPROVED/PROHIBITED/UNKNOWN, SPDX recursive-descent parser with AND/OR/WITH/parentheses/LicenseRef, legacy-name normalisation, explicitly reviewed exceptions with expiry, `evaluate_licence()`, `check_licence_matrix()`, `check_file_conformance()`, `check_notice_coverage()`, CLI `--check-matrix`/`--check-file-conformance`/`--check-notice`); `lab/tests/test_licence_matrix.py` (47 tests pass on current commit: approved, conditionally-approved requiring exception, prohibited copyleft, unknown SPDX id, LicenseRef, AND/OR/WITH, malformed expression, missing metadata, ambiguous metadata, transitive/build dependency violations, lockfile/SBOM mismatch, upgrade-introduced violation, unexpired/expired exceptions, file-type conformance, NOTICE coverage, dataclass contracts); `.github/workflows/ci.yml` `en1-licence-matrix` job runs matrix + file conformance + NOTICE coverage on ubuntu-latest and windows-latest on every push/PR. SPDX catalogue pinned to 3.21. Matrix check passes against the installed `.venv` (torch 2.5.1+cu121, numpy 2.5.5, pytest 9.2.0, CUDA available). File-type conformance reports missing headers as non-fatal findings; wrong-licence declarations, matrix violations, and NOTICE coverage gaps fail CI. |
| EN-2 | A versioned inference API with a documented, tested contract | schema test on request and response; a breaking change requires a version bump | **TESTED** — `lab/deployment/contract.py` (SCHEMA_VERSION, REQUEST_FIELDS/RESPONSE_FIELDS, version-mismatch rejection); `lab/deployment/server.py` (LocalInferenceServer rejects mismatched versions); `lab/deployment/tests/test_deployment_contract.py` (17 tests: schema fields, round-trip, deterministic response, version mismatch rejected, version bump rejects old client requests and accepts matching ones). |
| EN-3 | Cost transparency: measured cost per 1M tokens = (runner $/min x measured minutes) for a named model on named hardware | benchmark job emits the calculation with its inputs | **TESTED** — `lab/hardware/__init__.py` (`cost_per_1m_tokens(runner_dollar_per_min, tokens_per_second)`); `lab/hardware/tests/test_hardware.py` verifies the formula using measured decode throughput (185.40 tokens/s, this runner) and an example runner rate ($0.10/min, clearly an example); `docs/PERFORMANCE.md` records the cost reference with example rate and the standing rule that no cost target is claimed before a named runner rate is configured. |
| EN-4 | Observability: structured logs, counters, a health signal | log-format test plus health endpoint test | **TESTED** — `lab/telemetry.py` (structured JSON `TelemetryEvent`, Counter/Gauge/Histogram metrics, `HealthMonitor` with process/cpu/cuda/storage default checks, `health_endpoint()`); `lab/tests/test_telemetry.py` (event schema/redaction/health tests incl. `test_health_endpoint_returns_signal`); `docs/architecture/OBSERVABILITY_ADR.md`. |
| EN-5 | Operability: graceful shutdown on SIGTERM writes a resumable checkpoint | signal test asserting a valid checkpoint after SIGTERM | **TESTED** — `lab/train/resume.py` (SIGTERM handler sets a stop event; training loop stops at the next step boundary, saves model+optimizer+RNG+curve checkpoint, returns with `interrupted=True`); `lab/train/tests/test_resume.py::test_sigterm_graceful_shutdown_writes_resumable_checkpoint` passes (run stops early, checkpoint is loadable via `load_checkpoint`, resume rejoins the reference curve exactly). |
| EN-6 | No secrets in the repository or artifacts; scanning stays enabled | CI secret scan plus a test asserting no key-shaped strings in committed files | **TESTED** — `lab/security/secrets.py` scanner + `lab/security/tests/test_secrets.py::test_scan_repo_finds_no_secrets` passes on current commit (repo scan returns no findings); scan stays enabled in CI. |
| EN-7 | Certifications: SOC 2, ISO 27001, Common Criteria | none | OUT_OF_SCOPE |
| EN-8 | Service-level commitments to real customers | none | OUT_OF_SCOPE |

## Earned so far

| Requirement | Commit | Evidence |
|---|---|---|
| SP-2 | `32e3f50` | `docs/gate1/REPORT.md`, registry row `gate1-46732696720` |

## Real-corpus GPU training (supporting evidence; no grade maps to GPU training)

Verified on RTX 3050 Laptop GPU (4 GB VRAM, CUDA 12.1 via PyTorch cu121 wheels): dense decoder (d_model=192, n_layer=4, n_head=6, block_size=256, batch_size=32) trained on approved roneneldan/TinyStories revision f54c09fd (360k train / 40k val chars). device=cuda, max GPU utilisation 99%, max temperature 63 °C (under the 80 °C safety cap), val_loss 4.348 → 2.241 (seeds 7/8; repeated seed rejoins at 2.240 after pause/resume at step 100), params 1,842,048, VRAM peak 749.87 MB / 4096 MB, host data RAM ~8 MB (under 512 MB budget), registry_chain_valid=true, pause/resume verified. CPU training refused (`LAB_REQUIRE_GPU=1`, `require_gpu` config; 2 logical cores, below-normal priority). Evidence: `run_real_corpus_tinystories.py`, `lab/train/run.py`, `gpu_smoke.py`, `runs/real-corpus/seed_7.json`, `seed_8.json`, `registry.jsonl`. Honesty note (§5.4): establishes trainability/feasibility on real data, not superiority.

| SP-3 | `f02d55a` | `lab/deployment/tests/test_deployment_contract.py::test_predict_returns_deterministic_response` (greedy decode twice, identical completion_ids and logits_sha256) |
| SP-4 | `f02d55a` | `lab/train/resume.py` + `lab/train/tests/test_resume.py` (3 tests pass: rejoins curve, corrupt checkpoint starts fresh, missing checkpoint starts fresh) |
| SP-5 | `f02d55a` | `lab/train/checkpoint.py` + `lab/train/tests/test_checkpoint.py` (5 tests pass: round-trip, bit-flip raises, fallback, both-corrupt raises, missing manifest) |
| SP-7 | `f02d55a` | `lab/models/numeric_guard.py` + `lab/models/tests/test_numeric_guard.py` (10 tests pass: finite checks pass, NaN/Inf raise, dual-pass agreement passes) |
| ML-4 | `de244d1` | `lab/sbom.py` + `lab/licence_allowlist.py` + CI `ml4-supply-chain` job (9 SBOM tests + 5 licence tests pass; lockfile drift check verified) |
| ML-5 | `8b54de4` | `lab/security/capabilities.py` + `lab/security/tests/test_capabilities.py` (23 tests pass; deny-by-default verified; T-10 covered in threat-model suite) |
| ML-6 | `8b54de4` | `lab/safety/adversarial.py` + `lab/safety/tests/test_adversarial.py` (25 tests pass; baseline per-class pass rates measured and recorded) |
| ML-1 | `ed2a388` | `docs/security/THREAT-MODEL.md` + `lab/security/tests/test_threat_model.py` (9 threat classes covered: 6 tested pass via mitigation tests, 3 documented residual risk; 0 failing) |
| ML-2 | `ffe7ba9` | `lab/provenance.py` + `lab/tests/test_provenance.py` (6 tests pass: verifies every registry row for artifacts, commit SHA, run_url) |
| EN-1 | `7c8270c` | `lab/licence_matrix.py` + `lab/tests/test_licence_matrix.py` (47 tests pass) + CI `en1-licence-matrix` job; SPDX catalogue 3.21; matrix, file conformance, and NOTICE coverage checks all pass against installed `.venv` |
| EN-2 | `31334bf` | `lab/deployment/contract.py` + `lab/deployment/server.py` + `lab/deployment/tests/test_deployment_contract.py` (17 tests pass: schema fields, round-trip, deterministic response, version mismatch rejected, version bump rejects old/accepts matching) |
| EN-5 | `fd60322` | `lab/train/resume.py` + `lab/train/tests/test_resume.py` (SIGTERM graceful shutdown writes a resumable checkpoint; resume rejoins the reference curve exactly) |
| EN-3 | `e7a0618` | `lab/hardware/__init__.py` (`cost_per_1m_tokens`); `lab/hardware/tests/test_hardware.py` (cost formula test); `docs/PERFORMANCE.md` (cost reference with example runner rate) |
| EN-4 | this commit | `lab/telemetry.py` (structured JSON `TelemetryEvent`, Counter/Gauge/Histogram metrics, `HealthMonitor` + `health_endpoint()`); `lab/tests/test_telemetry.py` (event schema/redaction/health, incl. `test_health_endpoint_returns_signal`). |

## Which gate earns what

- Gate 1 (reproducibility): SP-2.
- Gate 2 (ablation): ML-1 in part, ML-6 on the dataset side.
- Gate 3 (scale): SP-6, EN-3.
- Gate 4 (hardening): SP-1, SP-4, SP-5, SP-7, ML-2 to ML-5, EN-1, EN-4, EN-5, EN-6.
- Gate 5 (ship): SP-3, EN-2.

Changing a requirement is itself a change: edit this file in its own commit and
record why in the message. Deleting a requirement to make a claim true is
forbidden.
