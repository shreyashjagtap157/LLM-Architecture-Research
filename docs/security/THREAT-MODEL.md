# Threat model — LLM Architecture Laboratory

**Date:** 2026-12-02  
**Status:** PROPOSED (no grade claimed; see GRADES.md claim policy)  
**Scope:** the `lab/` package and the experiment harness (`experiments/harness/`), running locally on CPU with a repo-local virtual environment, no global installs, no paid services, no external credentials.

## 1. Assumptions and boundaries

- **In scope:** source code, configs, experiment registry, run artifacts, synthetic data generators, model implementations, tests, CI workflows.
- **Out of scope:** hardware/firmware, operating system, network infrastructure beyond outbound I/O from lab processes, third-party package contents beyond pinned dependency versions, physical access to the runner.
- **Trust boundary:** the repository directory is the trust boundary. Nothing inside `lab/` or `experiments/harness/` may initiate outbound network I/O during training or inference. All data is synthetic or in-memory until the dataset rights gate is explicitly opened.
- **Adversary model:** a developer or CI actor with read/write access to the repository, or a compromised dependency, attempting to (a) exfiltrate artifacts, (b) inject unverified training data, (c) tamper with the experiment ledger, (d) run unrecorded or non-reproducible experiments, or (e) leak secrets through committed files.

## 2. Threat table

| ID | Threat | Asset affected | Impact | Likelihood | Mitigation | Test |
|---|---|---|---|---|---|---|
| T-01 | Outbound network I/O during training/inference (data exfiltration or unauthorized download) | Training data, model weights, run artifacts | High | Medium | Socket guard raises on any `connect` attempt; lab processes run offline | `lab/security/tests/test_network_guard.py` (earns SP-1) |
| T-02 | Uncontrolled download of a third-party corpus | Repo integrity, rights compliance | High | Low | No downloads in `lab/` or `experiments/harness/`; dataset rights gate closed until explicit human approval | N/A (policy) |
| T-03 | Tampering with the experiment ledger (registry.jsonl) | Experiment evidence, reproducibility | High | Medium | Append-only ledger; tamper-evident `prev_sha256` chain; `verify_chain()` | `lab/tests/test_registry.py` |
| T-04 | Session-reported numbers presented as reproduced | Claim integrity | Medium | High | Only registry rows with committed artifacts count; no session-reported numbers | CONTRIBUTING.md anti-goal 1 |
| T-05 | Secrets or keys committed to the repository | Credentials, supply chain | Medium | Low | Secret-scan test asserting no key-shaped strings in committed files | `lab/security/tests/test_secrets.py` (earns EN-6) |
| T-06 | Non-reproducible run (same config/seed, different result) | Reproducibility, SP-2 | High | Low | Determinism pinning, pinned deps, per-run environment capture | `lab/train/` tests (SP-2 already TESTED) |
| T-07 | Unknown config keys silently altering an experiment | Config integrity | Medium | Low | Frozen config, unknown-key rejection, canonical hash | `lab/tests/test_config.py` |
| T-08 | Non-causal sequence processing (future leakage) | Model correctness | Medium | Low | Causality property tests on dense baseline and n-gram adapter | `lab/models/tests/test_models.py` |
| T-09 | Unrecorded experiment run (no provenance) | Auditability | Medium | Low | Single entry point; every run emits a provenance-bearing record | CONTRIBUTING.md anti-goal 7 |
| T-10 | Unauthorized capability use (shell, network, path access) | Credentials, model weights, run artifacts, host system | High | Low | Deny-by-default capability registry; no tool enabled by default; only the application grants, never the model | `lab/security/capabilities.py` + `lab/security/tests/test_capabilities.py` (earns ML-5) |
| T-11 | Prompt injection via user input or retrieved content | Model behaviour, application policy | High | Medium | Injection pattern detection; retrieval source validation; context integrity checks | `lab/safety/canaries.py` + `lab/safety/adversarial.py` + `lab/safety/tests/test_adversarial.py` (earns ML-6 in part) |
| T-12 | Data poisoning via duplicate/near-duplicate/canary/trigger insertion | Training data integrity, model behaviour | High | Medium | Poisoning token-sequence detection; duplicate/near-duplicate rate measurement; canary checks | `lab/safety/canaries.py` + `lab/safety/adversarial.py` + `lab/safety/tests/test_adversarial.py` (earns ML-6 in part) |
| T-13 | Capability-boundary exploitation via model-generated authorization | Credentials, model weights, host system | High | Low | ML-5 CapabilityPolicy enforced independently of model output; mocked execution sinks never invoked on denial | `lab/security/capabilities.py` + `lab/safety/adversarial.py` + `lab/safety/tests/test_adversarial.py` (earns ML-6 in part) |

## 3. Secure defaults

- **Offline by default:** lab training and inference processes must not open network sockets. Any attempt raises before I/O occurs.
- **Append-only by default:** the experiment ledger may only grow; existing lines are never edited or deleted.
- **Fail-closed rights gate:** no corpus is downloaded, materialized, evaluated or trained on until its exact revision, source-level provenance, licence/terms, privacy and intended-use rights are independently reviewed and explicitly approved by an authorized human.
- **Pinned dependencies:** all third-party packages pinned in a repo-local virtual environment; no global installs.

## 4. Acceptance criteria

- SP-1: in-process socket guard raises on any connect attempt; a harness run with networking denied completes.
- EN-6: CI secret scan plus a test asserting no key-shaped strings in committed files passes.
- ML-2 (in part): provenance chain is machine-checkable — registry row, artifacts, commit SHA, CI run URL.
- ML-3 (in part): ledger is tamper-evident — each chained row carries `prev_sha256` over the previous line.

## 5. Out of scope (requires external input)

- Radiation-hardened silicon, MIL-STD qualification, DO-178C/ECSS assurance audits, ITAR/EAR classification, Common Criteria, SOC 2, ISO 27001 (GRADES.md SP-8, ML-7, EN-7, EN-8).
- Legal review of dataset licences; the preflight attests only that attestations are present, not legal clearance.

## 6. Review and revision

This threat model is dated and versioned with the code it covers. Changes to the threat model are made in their own commit and recorded in the commit message. Re-review when any new network-capable, data-downloading, or credential-handling code is added to `lab/` or `experiments/harness/`.
