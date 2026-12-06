# Continuation handoff - LLM Architecture Research

> **⚠️ This document is a historical snapshot from 19 November 2026.** It
> describes the repository state at that date (v9 character-level pilot as the
> runnable baseline, v10 spec as latest architecture) and contains outdated
> claims. It must not override the actual implementation. For the current
> validated state, see:
> - `docs/research/RESEARCH_SATURATION_REPORT_2026-12-04.md` (updated 2026-12-06)
> - `docs/research/EVIDENCE_MATRIX_2026-12-02.md` (updated 2026-12-06)
> - `docs/research/EXECUTABLE_ROADMAP_2026-12-02.md` (updated 2026-12-06)
> - `AGENT_STATUS_LOG.md` (Section 21.1 agent status log)
>
> **Current state as of 2026-12-06:**
> - GPU available (RTX 3050 Laptop, 4 GB VRAM, torch 2.5.1+cu121); real-corpus
>   GPU training verified on TinyStories rev `f54c09fd` (E-34, E-35)
> - Dataset-rights gate OPEN for TinyStories rev `f54c09fd` only
> - Full test suite: 533 passed, 2 pre-existing licence-allowlist failures
>   (not regressions)
> - Canonical commit: `78aee39` on `origin/main`
> - Experiments: dense feasibility (R-0), mixer ablation dense/GQA/MLA (R-1),
>   tokenizer char vs BPE (R-2), positional encoding learned vs RoPE (R-3),
>   block internals LayerNorm/GELU vs RMSNorm/SwiGLU (R-4)

**Snapshot date:** 19 November 2026  
**Current complete architecture specification:** v10  
**Runnable implementation baseline:** v9 character-level pilot  
- **Repository branch:** `main`
- **Canonical remote:** `https://github.com/shreyashjagtap157/LLM-Architecture-Research.git`
- **Branch policy:** continue on `main`; inspect its live head before each change and use fast-forward-only updates.
- **Import integrity:** the five-commit uploaded-bundle history is retained; the imported 145-file tree was verified identical before subsequent documentation, CI and prototype additions.

## Read first

1. `README.md`
2. `docs/status/CURRENT_STATUS_2026-11-19.md`
3. `docs/architecture/SOTA_LLM_Architecture_v10.md`
4. `docs/research/DYNAMIC_COMPUTE_SESSION_LOG.md`
5. `docs/research/EXPERIMENTAL_REVIEW.md`
6. `docs/NEXT_EXPERIMENTS.md`
7. `NOTICE.md`
8. `docs/research/DATASET_RIGHTS_REVIEW_2026-11-19.md`

## Verified in this package

- The architecture lineage and supporting docs v3–v9 are preserved under `history/` and the v9 pilot folder.
- `docs/architecture/SOTA_LLM_Architecture_v10.md` is the latest complete architecture specification recovered from the session.
- The v9 miniature pilot source, training/evaluation scripts, dataset exporter, configs, reports, checks, checkpoints and original inputs are present under `experiments/v9_character_pilot/` and `inputs/`.
- The v9 tests were run during packaging: `44 passed`.
- `verify_pilot_artifacts.py` ran during packaging and reported `137` checks passed.
- New isolated prototype: `experiments/v11_prototypes/local_ngram_adapter.py`, with `29` synthetic-tensor tests passing locally. This is newly authored research code, not recovered V11 source and not trained.
- A fresh, source-identified v9 repeat completed on 2026-11-19 at 07:52:46 UTC: two seeds × three profiles, 500 steps/run. It wrote six checkpoints and recorded trainer, exporter and dataset-manifest SHA-256 values in `results/pilot_results.json`; the aggregate metrics match the recorded pilot result.
- The uploaded bundle's five-commit history is present in GitHub `main`; the original bundle tip `304aa8e65c1a1ad36c59e404c082b11d0f4f771f` is an ancestor of the verified remote head.
- The GitHub `main` file tree is byte-for-byte content-identical at the Git object level to the uploaded bundle tree. Two intervening commits added and then removed an unrelated AetherOS prompt; it is absent from the final tree and history was preserved.
- Local verification on 2026-11-19: 145 SHA-256 manifest entries passed; v9 test suite 44/44 passed; artifact verifier 137/137 checks passed; dataset-exporter `--help` returned safely.

## Reported in the conversation, but not independently replayable from this bundle

The 18–19 November dynamic-computation work reported ACT recurrent refinement, token-selective attention, teacher-supervised value-of-computation routing and pair/N-gram residual adapter experiments. The findings and failures are transcribed in `docs/research/DYNAMIC_COMPUTE_SESSION_LOG.md` with explicit provenance labels.

The recovered runtime contained the v10 specification and the v9 pilot archive, but did not contain the `src/llm_arch/`, V11 dynamic-compute scripts, per-seed V11 result JSON/CSV files, or ACT/V.O.C. checkpoints referred to in earlier generated handoff drafts. Those drafts are preserved under `history/session_handoffs/` and are marked superseded. Do not treat their claimed test counts or file tree as a currently runnable V11 implementation.

## Main findings

- The small v9 P1 hybrid candidate modestly beat dense P0 but was slower and lost to the smoothed bigram model on the tiny excerpt. It is a feasibility experiment, not evidence of useful LLM quality.
- The later session reported that a pair/N-gram residual adapter beat a near-parameter-matched wider FFN on one character corpus across three seeds. This is a promising hypothesis that must be recovered/reimplemented and re-tested on a lawful subword dataset.
- ACT and value-of-computation mechanisms can reduce abstract recurrent token-step counts, but the Python reference paths were slower on CPU. Several controller/evaluation bugs were found and corrected during the session; only corrected, validation-selected experiments should be considered in follow-up work.
- Token-selective attention routing must be strictly causal. Global top-k selection over the entire sequence was rejected because future tokens could influence earlier routing decisions.

## Immediate continuation plan

1. Recreate and commit the V11 dynamic-compute model code from the experiment log; do not pretend it is already in this bundle.
2. Add tests for causality, halting-mass conservation, ponder gradients, hard/soft routing agreement, reset isolation and parameter matching.
3. Re-run ACT, TSA and V.O.C. as separate experiments with exact launch-time code hashes and per-seed result artifacts.
4. Recover/implement the pair-N-gram adapter, compare against a parameter-matched wider FFN, and test a fixed-budget hashed/factorized subword version.
5. Read `docs/research/DATASET_RIGHTS_REVIEW_2026-11-19.md`; do not assume any candidate's aggregate licence tag clears every underlying source or intended model release.
6. Obtain a complete immutable dataset revision with source-level rights cleared for the intended training uses. Do not train commercially on the bundled excerpt without an independent rights review.
7. Use `experiments/v11_prototypes/dataset_rights_manifest.template.json` to prepare a pending rights manifest. The default must fail closed; only a human-reviewed manifest may pass the preflight, and a pass is not legal clearance.
8. Run `experiments/v11_prototypes/audit_ngram_collisions.py` on a locally prepared, rights-cleared token-ID file. Record per-order collisions and table/optimizer memory estimates; note the tool's O(unique n-gram types) memory use.
9. Benchmark the untrained adapter against statistical n-gram and parameter-matched neural controls. Do not treat unit tests or collision statistics as model-quality evidence.
10. Train a small subword example model only after data/compute constraints are specified. Keep full-model scale-up blocked until matched ablations demonstrate a quality/efficiency improvement.
11. For dynamic compute, optimize actual target-hardware kernels and report wall-clock latency/throughput/energy—not only skipped theoretical token-steps.

## GitHub publication and safety

The intended target now exists and contains the project on `main`; publication is complete. See `PUBLISHING.md` for safe synchronization instructions. Do not push into the separate `Dynamic-Neural-Computing` project. GitHub currently reports this repository as public, while `NOTICE.md` still records unresolved data/source redistribution rights. Treat visibility as an open publication-risk decision; no rights clearance is implied by the successful push.


## Latest validation checkpoint — 2026-11-19

- GitHub Actions run `44542481592` passed on the dataset-rights preflight commit.
- The complete V11 prototype test directory passed in CI: **29 tests**.
- The v9 regression suite passed: **44 tests**.
- The v9 artifact verifier passed: **137 checks**.
- SHA-256 manifest regeneration and verification passed; the bot advanced `main` to `5b00e36aba6c69d7ca2ad1403952412a0ceabad0` with 158 manifest entries.
- No corpus was downloaded or trained on; no dataset has been approved by the rights review. The rights checker only validates attestation structure and does not constitute legal clearance.
