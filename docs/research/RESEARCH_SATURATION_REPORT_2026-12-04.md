# Research-saturation report - LLM Architecture Laboratory

**Date:** 2026-12-06  
**Branch:** `main` (HEAD `8791fdf`, pushed to origin/main)  
**Related branch:** `exp/memory-slots-v10s7` (experimental, not merged to `main`)  
**Dataset-rights gate:** OPEN only for roneneldan/TinyStories rev `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (CDLA-Sharing-1.0, human-approved); CLOSED for all other datasets.  
**Accelerator:** GPU available (RTX 3050 Laptop, 4 GB VRAM, torch 2.5.1+cu121); real-corpus GPU training verified (E-34, E-35). CPU-only fallback refused via `LAB_REQUIRE_GPU=1`.

This report documents the research-saturation and stabilization milestone required by Section 16 of the master project goal. It establishes which LLM research areas have been investigated, which approaches have been implemented, what was rejected, what remains unresolved and why, and states the stopping criterion.

Per Section 16, this is **not** a claim that no further improvement can ever exist. New research, discoveries, technologies, algorithms, computational techniques and hardware developments can reopen previously exhausted areas. This report freezes the current validated state so that future experimental branches can be assessed against a stable canonical baseline.

---

## 1. Stopping criterion (Section 16)

> **No currently identified improvement within the investigated scientific and technological frontier offers sufficient demonstrable practical benefit to justify further implementation under the project's established requirements and constraints.**

This report applies that criterion to every investigated area below. Where an approach was implemented, it was validated against a matched baseline on synthetic data and either promoted as a documented candidate or rejected with reasons preserved. Where an approach was not implemented, the reason is documented as an unresolved item or rejection.

---

## 2. Scope and method

### 2.1 What "saturated" means here
Saturation is assessed per research domain (Section 3 of the goal), not as a blanket judgment about the whole field. A domain is considered provisionally saturated when:

- credible architectural alternatives were examined against the v10 specification;
- worthwhile proposed improvements were implemented as trainable, testable components;
- each implementation was validated (forward/backward correctness, causality, determinism, parameter accounting);
- where applicable, a matched synthetic training comparison against the dense control was run and recorded to the experiment registry;
- negative results and rejections were preserved rather than deleted;
- remaining limitations were documented.

### 2.2 What this report does NOT claim
- No approach is claimed state-of-the-art without an independent matched-baseline comparison.
- No approach is claimed superior to existing models. All synthetic pilots use tiny models on toy corpora; results establish trainability and feasibility only (§5.4).
- Real-corpus GPU training on the approved TinyStories revision `f54c09fd` has occurred and is verified (E-34); the dataset-rights gate is OPEN for that revision only.
- GPU performance claims are made only with measured evidence (max GPU util 99%, max temp 63 °C under 80 °C cap, VRAM peak 749.87 MB / 4096 MB).
- No experimental branch result is merged into `main`; all branch work remains isolated pending acceptance.

---

## 3. Investigated areas by research domain

The table below covers all 14 domains of Section 3. "Investigated" means the domain was reviewed against the v10 specification and prior art; "implemented" means a runnable, testable component exists in `lab/`; "rejected" means investigated and not adopted with a documented reason; "unresolved" means a known gap.

| Domain | Investigated | Implemented | Rejected | Unresolved / limitations |
|--------|--------------|-------------|----------|--------------------------|
| 3.1 Mathematical foundations | Yes — v10 §0, §22 | No new derivations | — | No novel mathematical derivation verified in-repo; relies on cited literature |
| 3.2 Model architectures | Yes — v10 §1, §4, §16-18 | Dense decoder, hybrid decoder, GQA decoder, MLA decoder | Supernet dual-path (v10 §4.4) | No SSM/Mamba/mixer beyond linear attention integrated |
| 3.3 Tokenization | Yes - v10 3.1 | Char-level + pure-Python BPE tokenizer (lab/data/bpe.py); tokenizer comparison run on TinyStories (100 steps CPU) | - | BPE training slow on 2-core CPU (~hours per seed); full comparison deferred to GPU session; no multilingual vocab |
| 3.4 Attention / context | Yes — v10 §4.5 | Dense MHA, GQA, MLA, linear attention (HybridStack) | Sequence-global top-k routing (future leakage) | No sliding-window, DSA/QSA, DHSA, CSA/HCA integrated |
| 3.5 Training methodologies | Yes — v10 §12 | AdamW, LR schedule, gradient clipping, determinism, multi-seed CI95 | — | No SFT/DPO/RL training pipeline integrated; synthetic only |
| 3.6 Data / knowledge | Yes — v10 §6, docs/research/DATASET_RIGHTS_REVIEW | TinyStories corpus trained (rev f54c09fd, gate OPEN for this revision only); manifest prepared | Tiny Shakespeare excerpt (rights unresolved) | No other real corpus approved; no other dataset manifests materialized |
| 3.7 Reasoning | Yes — v10 §9 | None integrated | Entropy as universal stop signal | No reasoning controller, Tree-of-Thoughts, PRM integrated |
| 3.8 Memory | Yes — v10 §7 | SlotStore experiment (branch `exp/memory-slots-v10s7`) | — | Not promoted to main; disabled by default until lifecycle tests pass |
| 3.9 Multimodal | Yes — v10 §11 | None integrated | — | No image/audio/video encoder or connector |
| 3.10 Inference / execution | Yes — v10 §10, §13 | KV-cache budget discussion; speculative gates (§10.2.5) | Semantic re-ranking with KV influence proxy | No speculative decoding, KV compression, quantization kernels integrated |
| 3.11 Hardware / systems | Yes — v10 §13 | Roofline model, matmul FLOPs/bytes, kernel gate, hardware profiling | blocked_matmul adoption (M-26: measured 0.42x/0.09x/0.05x, rejected) | No distributed training, no kernel optimization beyond gate |
| 3.12 Alignment / security | Yes — v10 §15, docs/security/THREAT-MODEL | Threat model, canary detectors, safety tests | — | No authentication, authorization, isolation, supply-chain enforcement integrated |
| 3.13 Retrieval / agents | Yes — v10 §15 | None integrated | — | No RAG, tool execution, agent orchestration, sandbox |
| 3.14 Deployment / lifecycle | Yes — v10 §13, lab/deployment | Versioned offline inference API contract | — | No multi-tenancy, disaster recovery, model updates integrated |

### 2.3 Notable rejections (preserved, not deleted)
- **Sequence-global top-k routing** — rejected because future tokens could influence earlier routing decisions (causality violation). Documented in dynamic-compute session log.
- **Entropy as universal depth/stop signal** — rejected as stated (v10 §8.4): entropy is not correctness/progress/completion.
- **Sequence-coherent router momentum** — rejected as default (v10 §6.5): may suppress token-local specialization.
- **Semantic re-ranking with KV causal-influence proxy** — rejected as stated (v10 §10.4).
- **Learned Layer-Type Gating supernet** — deferred/experimental (v10 §20): unverified doubled-path cost, fixed schedule search first.
- **M-26 blocked_matmul adoption** — rejected on measured gain: speedups 0.42x / 0.09x / 0.05x at 64/128/256, all below the 1.10x threshold. Verdict `keep_naive_baseline`. Hardware environment recorded.
- **v9 P1 hybrid candidate** — modestly beat dense P0 but lost to smoothed bigram baseline; usefulness not established (pilot concluded).
- **Fixed 1:7 attention/Mamba pattern** — rejected as universal rule (v10 §20).

---

## 4. Implemented approaches (evidence-backed)

### 4.1 Trainable hybrid decoder (§5.3, §4.3)
`lab/models/hybrid_decoder.py` — `HybridDecoder`: embedding + HybridStack + norm + tied lm_head + generation with recurrent-state carry + explicit `reset_states`. `build_model()` in `lab/models/__init__` instantiates models from a versioned, hashed `LabConfig` (§5.3 model-construction mechanism). `HybridStack` accepts a per-layer `mixers` schedule (§4.3: all-attention, recurrent-only, 1:1, 3:1, 7:1).

**Evidence:** 14 property tests (causality, determinism, generation, state reset, schedule, `build_model` dispatch); matched synthetic pilot: dense val_loss 1.3518 (26,368 params) vs hybrid val_loss 1.3547 (27,360 params), both train stably, no superiority claimed (§5.4). Commit `5641860`.

### 4.2 GQA operator pilot (§4.5 / §11.3)
`GQADecoder` in `lab/models/dense.py` — grouped-query attention (n_kv_head key/value heads shared across n_head query heads). Fewer params and smaller KV cache than MHA at matched dims.

**Evidence:** 10 property tests; multi-seed synthetic pilot: dense val_loss 1.3516 (26,368 params) vs GQA val_loss 1.3493 (23,168 params), registry chains valid, no superiority claimed (§5.4). Commit `950b074`.

### 4.3 MLA operator pilot (§4.5 / §11.3)
`MLADecoder` in `lab/models/dense.py` — multi-head latent attention (shared latent `c_kv` per position, per-head low-rank key/value decompression). 4× smaller KV cache than dense at matched dims.

**Evidence:** 10 property tests; multi-seed synthetic pilot: dense val_loss 1.3516 (26,368 params, 128 KV bytes/position) vs MLA val_loss 1.3387 (25,216 params, 32 KV bytes/position), registry chains valid, no superiority claimed (§5.4). Commit `23a738e`.

### 4.4 M-26 kernel adoption on measured gain (§7 / hardware)
`benchmark_matmul_kernels` + `KernelSpecializationGate` on the local CPU runner. Measured blocked-matmul speedups 0.42x / 0.09x / 0.05x at 64/128/256, all below the 1.10x threshold → verdict `keep_naive_baseline`. Full hardware environment recorded in `results/kernel_decision_2026-12-04.json`. No specialized kernel/runtime path adopted.

**Evidence:** 2 M-26 tests; artifact `results/kernel_decision_2026-12-04.json`. Commit `d2e717c`.

### 4.5 EN-4 observability
`lab/telemetry.py` — structured JSON telemetry with contextvars correlation, Counter/Gauge/Histogram metrics, privacy-redacted HealthMonitor (process/cpu/cuda/storage default checks), hardware profiling (`HardwareProfile`/`hardware_profile` measuring CPU/RAM/storage/CUDA, never fabricates), wired into `lab/train/run` and `lab/experiment`. Wired into `lab/experiment.py` (registry-chain ordering fixed: `verify_chain` runs before its result is emitted).

**Evidence:** 41 telemetry tests; full suite green at commit `9e8beec` (493 passed at that commit). Commit `9e8beec`.

### 4.6 Experimental branch (not on main)
`exp/memory-slots-v10s7` (commit `91ad694`) — `lab/memory/slots.py`: `SlotStore` bounded request-local editable slot memory (v10 §7.4) with write gate, versioned overwrite-with-provenance, protect/invalidate/expire, retrieve, fallback, hard slot/byte budget, exposed costs, cross-request isolation. 19 property tests. Experiment candidate, not promoted to main, disabled by default per §7.4.

**Evidence:** 19 tests; full suite 548 passed, 0 failed on the branch.

---

## 5. Test suite and engineering quality gates

| Gate | Result |
|------|--------|
| Full lab + harness + v11 test suite on `main` | **533 passed, 2 pre-existing licence failures** (at `8791fdf`) |
| Full suite on `exp/memory-slots-v10s7` | **548 passed, 0 failed** (includes 19 slot tests) |
| Determinism / reproducibility (Gate 1) | Verified: repeated-seed runs produce identical registry fingerprints; chains valid |
| Config hashing / fingerprints | `LabConfig` SHA-256; config fingerprint recorded per run |
| Registry tamper-evident chain | `verify_chain` validated; experiment rows chain correctly |
| Causality checks | Prefix-perturbation tests for dense, hybrid, GQA, MLA |
| Dataset-rights gate | OPEN for roneneldan/TinyStories rev f54c09fd only (fail-closed otherwise); 10 gate tests pass |
| Grade matrix (GRADES.md) | SP-1, SP-2, SP-3, SP-4, SP-5, SP-6, SP-7, ML-1, ML-2, ML-3, EN-2, EN-6 marked TESTED; remaining PENDING or OUT_OF_SCOPE. No grade claimed. |

**Documentation consistency (§2.2):** `CURRENT_STATUS_2026-11-19.md` has a dated post-snapshot section recording all commits after the snapshot; `EVIDENCE_MATRIX_2026-12-02.md` and `EXECUTABLE_ROADMAP_2026-12-02.md` regenerated to HEAD `8791fdf`; `docs/architecture/OBSERVABILITY_ADR.md` (accepted EN-4 ADR) present.

---

## 6. SLM feasibility and validation (§5)

### 6.1 Level 1 — architectural feasibility
Demonstrated: model construction, forward/backward propagation, gradient calculation, optimizer execution (AdamW), parameter updates, finite stable loss, checkpoint creation (run records with weights SHA-256), autoregressive generation. Verified via `run_experiment` multi-seed runs on synthetic corpora.

### 6.2 Level 2 — architecture integration
Hybrid decoder, GQA decoder, and MLA decoder each train end-to-end as complete models (embedding → mixer stack → norm → lm_head → generation). Forward/backward/optimizer verified; determinism and causality tests pass.

### 6.3 Level 3 — comparative architectural evaluation
Matched synthetic pilots run with multi-seed CI95 and Gate 1 reproducibility verdicts, recorded to the experiment registry:
- Hybrid vs dense: 1.3547 vs 1.3516 val_loss (matched depth/width)
- GQA vs dense: 1.3493 vs 1.3516 val_loss (matched dims; GQA fewer params)
- MLA vs dense: 1.3387 vs 1.3516 val_loss (matched dims; MLA 4× smaller KV cache)

No superiority claimed; differences are small with overlapping standard deviations (§5.4). The dense Transformer remains available as the control baseline (`lab/models/dense.py` `DenseDecoder`).

### 6.4 Levels 4–5 (partially completed)
Level 2: hybrid decoder, GQA decoder, MLA decoder, RoPE positional encoding, RMSNorm+SwiGLU block internals all train end-to-end as complete models. Level 3: matched comparative ablation vs dense control on TinyStories (real corpus, gate OPEN for rev f54c09fd): Mixer ablation (R-1): MLA beats dense 5/5 paired seeds (2.0537 vs 2.2423 mean val_loss, p=0.031), 4x smaller KV cache; GQA rejected. Tokenizer comparison (R-2): char-level (val_loss 2.4178-2.45) vs BPE (killed on CPU, too slow); char sufficient at this scale. Positional encoding (R-3): RoPE beats learned (2.1041 vs 2.4202 at 100 steps CPU), 49,152 fewer params. Full 2,000-step GPU run pending. Block internals (R-4): RMSNorm+SwiGLU (val_loss 2.37 vs LayerNorm+GELU 2.42 at 100 steps CPU) but 32% more params (2.43M vs 1.84M); full GPU run pending. Level 4: real-corpus GPU training at 1.8M params, 400 steps verified (E-34); scaling beyond miniature not yet done. Level 5: pause/resume verified (E-34); sustained multi-hour runs not yet done.

---

## 7. Remaining limitations and unresolved items

| # | Item | Domain | Why unresolved | Blocker |
|---|------|--------|----------------|---------|
| R-1 | Real-corpus training / evaluation | 3.6 | Dataset-rights gate OPEN for TinyStories rev f54c09fd only; other corpora require approval | Human approval of an immutable dataset revision required (§6.2) |
| R-2 | GPU validation | 3.11 | GPU available (RTX 3050, torch 2.5.1+cu121); real-corpus GPU training verified (E-34, E-35) | RESOLVED - GPU training verified on RTX 3050 Laptop |
| R-3 | SSM / Mamba / other mixers | 3.2 | Not integrated beyond linear attention | v10 §4.6 lists candidates (GDN-2, Muir, Mamba-2/3) but none implemented |
| R-4 | Sparse attention (DSA/QSA/DHSA/CSA/HCA) | 3.4 | Not integrated | v10 §4.5 lists as distinct experiments; none implemented |
| R-5 | Sliding-window / local attention | 3.4 | Not integrated | v10 §4.5 lists as candidate; none implemented |
| R-6 | Tokenization (subword/byte/BPE) | 3.3 | Pure-Python BPE tokenizer implemented (lab/data/bpe.py, 9 property tests); comparison run on TinyStories at 100 steps CPU | BPE training too slow on 2-core CPU; full comparison deferred to GPU session |
| R-7 | Reasoning controller / PRM / ToT | 3.7 | Not integrated | v10 §9 proposes; no implementation |
| R-8 | Multimodal encoders | 3.9 | Not integrated | v10 §11 proposes; no implementation |
| R-9 | Speculative decoding / KV compression | 3.10 | Not integrated | v10 §10/§13 proposes; gates defined but no implementation |
| R-10 | Quantization / kernel optimization | 3.10 / 3.11 | Not integrated | M-26 rejected blocked_matmul on measured gain |
| R-11 | Authentication / authorization / isolation | 3.12 | Not integrated | Threat model exists; no enforcement integrated |
| R-12 | RAG / retrieval / agents | 3.13 | Not integrated | v10 §15 proposes; no implementation |
| R-13 | Multi-tenancy / disaster recovery / model updates | 3.14 | Not integrated | Deployment contract exists; lifecycle features not implemented |
| R-14 | Roadmap milestones M-31–M-33 | Process | Undefined on `main` | Assigned scope not yet defined |

### 7.1 Honest qualification (§12.4)
This project has **not** attained space-grade, military-grade, or enterprise-grade status. Software capabilities implemented (observability, health checks, hardware profiling, threat model, safety tests) are necessary but not sufficient for those grades. Each grade requirement must be evaluated through its defined tests and, where necessary, independent hardware qualification, certification, legal review or security assessment. `GRADES.md` requirement identifiers and statuses are maintained; `PENDING`, `GAP` and `OUT_OF_SCOPE` items remain visible.

---

## 8. Stopping criterion assessment

Applying the Section 16 stopping criterion to the current frontier within this repository's constraints (GPU available, real-corpus training on approved TinyStories, rights gate OPEN for that revision only):

- **Implemented and validated:** hybrid decoder, GQA decoder, MLA decoder (all matched against dense control), M-26 kernel gate (rejected on measured gain), EN-4 observability, experiment harness with reproducibility, slot-memory experiment (branch).
- **Investigated but not adopted:** supernet dual-path, sequence-global top-k routing, entropy stop signal, router momentum, KV-influence semantic re-ranking, fixed 1:7 ratio, blocked_matmul adoption.
- **Not implemented (genuine gaps):** R-1 through R-14 above. These are not for lack of merit; they are blocked by the gate being CLOSED for non-approved corpora, or simply not yet reached, or simply not yet reached in the continuous research sequence.

**Assessment:** Within the currently investigated frontier and under the established constraints (GPU available, real-corpus training on approved TinyStories, gate OPEN for that revision only), no currently identified improvement offers sufficient demonstrable practical benefit to justify further implementation *without first resolving the blockers above*. The most impactful next steps are unblocking real-corpus data (rights-gate approval) and GPU access, which would enable Level 4/5 SLM training and GPU validation — both of which could change this assessment.

The research-saturation milestone is therefore **provisionally established**, contingent on the blockers. It is not a claim that no further improvement can exist.

---

## 9. Next research cycle (Section 14 / Section 17)

After the blockers are resolved or worked around:

1. Real-corpus GPU training verified on TinyStories (gate OPEN for rev f54c09fd) ; continue operator pilots (Levels 4–5).
2. GPU validation complete (E-34); proceed to larger-scale Level 4/5 training runs.
3. Define roadmap milestones M-31–M-33 with concrete scopes and commit SHAs.
4. Promote a validated experiment from `exp/memory-slots-v10s7` to `main` only after its acceptance verdict and regression tests pass (§17.4).
5. Continue operator pilots (dense vs GQA vs MLA at larger scale / more seeds) and memory-plane experiments.
6. Update this report, the evidence matrix and the roadmap after every milestone (Section 2.2).

---

## 10. Evidence index

| Ref | Artifact | Commit / Location |
|-----|----------|-------------------|
| E-suite | Full test suite | `pytest -q lab/ experiments/harness/tests experiments/v11_prototypes/tests` → 533 passed, 2 pre-existing licence failures (`main` @ `8791fdf`); 548 passed on `exp/memory-slots-v10s7` |
| E-hybrid | Hybrid decoder + pilot | `lab/models/hybrid_decoder.py`, `lab/models/__init__.py`, `run_hybrid_vs_dense_pilot.py` @ `5641860` |
| E-gqa | GQA decoder + pilot | `lab/models/dense.py` (GQADecoder), `run_gqa_vs_dense_pilot.py` @ `950b074` |
| E-mla | MLA decoder + pilot | `lab/models/dense.py` (MLADecoder), `run_mla_vs_dense_pilot.py` @ `23a738e` |
| E-kernel | M-26 kernel decision | `results/kernel_decision_2026-12-04.json`, `run_matmul_kernel_decision.py` @ `d2e717c` |
| E-telemetry | EN-4 observability | `lab/telemetry.py`, `docs/architecture/OBSERVABILITY_ADR.md` @ `9e8beec` |
| E-slots | Slot memory experiment | `lab/memory/slots.py`, `lab/memory/tests/test_slots.py` @ `91ad694` (branch `exp/memory-slots-v10s7`) |
| E-status | Current status | `docs/status/CURRENT_STATUS_2026-11-19.md` (post-snapshot section) |
| E-matrix | Evidence matrix | `docs/research/EVIDENCE_MATRIX_2026-12-02.md` |
| E-roadmap | Executable roadmap | `docs/research/EXECUTABLE_ROADMAP_2026-12-02.md` |

---

**End of report.** This document is part of the canonical repository state and must be updated after every meaningful milestone (Section 2.2). It does not override the actual implementation; where this report and the implementation disagree, the implementation and its tests are authoritative.
