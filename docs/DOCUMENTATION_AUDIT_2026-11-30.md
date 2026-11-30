# LLM Architecture Research — Documentation Audit — 2026-11-30

Scope: documentation-only audit performed through a connector-based repository scan on 2026-11-30. No training, test, or verification command was executed by this audit. Observations come from the repository's own documentation and commit history as observed on this date.

## Purpose and snapshot

Preserves the LLM architecture research progression from the original v2 synthesis through v9, the v10 architecture specification, the v9 runnable example-model pilot, and the dynamic-computation experiments discussed in the 18-19 November 2026 sessions. Snapshot 2026-11-19; current architecture specification v10; experiment baseline v9 miniature character-model pilot; V10/V11 session experiments' evidence only partially reproducible from this bundle.

## Research status recorded by README

- Example-model training demonstrated at small character-model scale only. The v9 hybrid candidate did not beat the smoothed bigram control on its tiny excerpt. Later session experiments reported promising N-gram/pair-adapter accuracy gains and adaptive-computation trade-offs, but the original V11 source code and raw artifacts were not recoverable into this snapshot. A newly authored hashed n-gram adapter and collision/storage audit exist under experiments/v11_prototypes/ (untrained; validated only with synthetic tests).
- Verified checks at packaging: v9 test suite 44 tests passed; v9 artifact verifier 137 checks passed; isolated V11 prototype suite 29 synthetic tests (local contracts only, not model quality).
- Explicit non-claims: full v10 synthesis not implemented as one model; no official subword LLM trained; dynamic computation not shown to improve end-to-end latency (reference Python routing paths reported slower on CPU despite reducing abstract token-step counts); no full online-dataset training (v9 pilot used a 29,926-byte Tiny Shakespeare excerpt from a public GitHub blob; remote compute returned HTTP 402); no commercial or production data rights for the bundled excerpt; V11 session results not independently reproducible.
- Data selection: no dataset approved for further training; Tiny Shakespeare excerpt exploratory-only; dataset-rights review at docs/research/DATASET_RIGHTS_REVIEW_2026-11-19.md governs before materializing any new corpus; fail-closed dataset rights preflight added in code.
- Rights and visibility warning: the repository intentionally has no blanket license; NOTICE.md records unresolved redistribution/training-use questions; public visibility is not rights clearance; consider making the repository private until the rights review completes.

## Repository structure (from README)

- docs/ (architecture/SOTA_LLM_Architecture_v10.md; research/ dynamic-compute session log, experimental review, dataset rights review, prior-art comparison; status/CURRENT_STATUS_2026-11-19.md; NEXT_EXPERIMENTS.md), experiments/ (v9_character_pilot runnable code/reports/tests/checkpoints; v11_prototypes untrained adapter + collision audit + rights preflight), history/ (v3-v8, v9, packages, session_handoffs), inputs/ (original user-provided v2 text, idea archive, prior packages), HANDOFF.md, NOTICE.md, PUBLISHING.md, CHANGELOG.md.
- Runnable from snapshot: experiments/v9_character_pilot with requirements/pilot requirements, pytest (test_dataset_pipeline.py, test_validate_architecture_package.py), verify_pilot_artifacts.py, prepare_hf_dataset.py; WARNING documented that train_pilot.py ignores --help and starts the complete six-run CPU pilot (500 steps/profile/seed), overwriting results/.
- Environment: CPU-only container, Python 3.13.5, PyTorch 2.10.0+cpu.

## Git and publication state (from README)

- Canonical remote main; initial root tree verified identical to the imported GitHub tree (145 tracked files); the five original bundle commits remain ancestors of live main; CI may create checksum-refresh commits, so inspect the current head before synchronizing.
- Two later commits briefly added and then removed an unrelated AetherOS prompt; original imported tree preserved, history not rewritten, prompt absent from the current file tree.

## Observed activity (commit history, 2026-11-19)

- chore: refresh SHA-256 manifest (multiple)
- docs: record dataset rights gate and CI verification
- feat(research): add fail-closed dataset rights preflight
- docs(research): record dataset rights and provenance review

## Observations and recommended documentation actions

1. HANDOFF.md is the designated continuation entry point; it and docs/status/CURRENT_STATUS_2026-11-19.md are the newest status documents and are consistent with the README; no stale top-level status found.
2. The visibility warning (public repo, no blanket license, unresolved rights) is the highest-priority open item; either complete the rights review or make the repository private, and record the decision in NOTICE.md.
3. The missing V11 source/raw artifacts are the main reproducibility gap; when the original session workspace is recovered, register the artifacts and re-run the collision/storage audit on real data rather than synthetic tests.
4. train_pilot.py's documented WARNING (ignores --help, overwrites results/) is unusual; a small guard or a separate CLI entry would remove the footgun, but any change should preserve the six-run pilot semantics.
5. Keep dataset rights preflight fail-closed as new corpora are considered; the rights review document should remain the single approval gate.
