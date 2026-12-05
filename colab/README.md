# Google Colab setup — real-corpus LLM training

This folder connects the lab's GPU training to Google Colab (GPU runtime) with
datasets/outputs on Google Drive. Two entry points:

1. **`train_tinystories.ipynb`** — open in Colab, mount Drive, install GPU torch,
   download the approved TinyStories revision, train, save records to Drive.
2. **`colab_mcp_client.py`** — programmatic MCP client to create/run Colab
   runtimes and transfer files via the runtime HTTP proxy (for external
   orchestration, not required to run the notebook).

## Prerequisites you must provide (I cannot do these for you)

| Item | Why | How |
|------|-----|-----|
| Google account with Colab access | create/run runtimes | sign in at colab.research.google.com |
| Colab MCP bearer token | authenticate `colab_mcp_client.py` | Google OAuth 2.0 flow; set `COLAB_MCP_TOKEN` env var |
| GPU runtime shape | training needs CUDA | Colab: `Runtime → Change runtime type → T4 GPU` (free tier quota-limited) |
| Google Drive | persist outputs/checkpoints | mounted in the notebook via `drive.mount()` |

## 1) Run the notebook (simplest path)

1. Upload `colab/train_tinystories.ipynb` to Google Drive or open it directly in
   Colab (`File → Upload notebook`).
2. Connect a GPU runtime: `Runtime → Change runtime type → T4 GPU`.
3. Run all cells:
   - Mounts `/content/drive` and creates `MyDrive/llm-architecture-research/runs/real-corpus/`.
   - Installs `torch==2.5.1+cu121` + `huggingface_hub==2.5.0` (matches the local venv).
   - Downloads the approved `roneneldan/TinyStories` revision
     `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` from Hugging Face (public,
     CDLA-Sharing-1.0, dataset-rights gate OPEN for this revision only).
   - Trains the dense decoder on GPU (device=cuda, 99% util expected, val_loss
     4.348 → 2.241 locally), with pause/resume checkpoints every 100 steps.
   - Copies outputs (run records, `registry.jsonl`, aggregate, fingerprint) to
     Drive.
4. To pause: create `/content/colab-runs/PAUSE` (an empty file) — training stops
   at the next checkpoint. Resume by re-running with `--resume --seed 7`.

## 2) Use the MCP client (external orchestration)

```python
import os
from colab.colab_mcp_client import ColabMCPClient

client = ColabMCPClient(token=os.environ["COLAB_MCP_TOKEN"])

# Reuse an existing runtime if you have one; otherwise create a GPU one.
specs = client.list_runtime_specs()          # pick an eligible GPU spec
gpu_spec = next(s for s in specs if "T4" in s.get("displayName", ""))
runtime = client.create_runtime(gpu_spec["name"])  # slow, quota-limited

# Execute the training in a kernel session.
client.execute_code(
    runtime["name"],
    "!nvidia-smi && python -u /content/run_real_corpus_tinystories.py",
    execution_id="<fresh-uuid>",
)

# Transfer files via the runtime HTTP proxy (token auto-refreshed via get_runtime).
client.upload_file(runtime["name"], "local.py", "remote.py")
client.download_file(runtime["name"], "remote/result.json", "./result.json")

client.delete_runtime(runtime["name"])  # free quota when done
```

Notes from the MCP reference:
- `create_runtime` is slow and quota-limited — reuse runtimes via `list_runtimes`
  when you can; use a new `create_session` to isolate state rather than a new runtime.
- Pass a fresh UUID `requestId`/`executionId` per call; repeat the identical call
  after `DEADLINE_EXCEEDED` to reattach.
- The runtime file-proxy token expires ~1 hour; call `get_runtime` again for a new one.
- `delete_runtime` destroys files/sessions on it — only delete when you're done.

## Dataset rights

Training uses only the human-approved `roneneldan/TinyStories` revision
`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (~1.94 GB total, < 5 GB). No other
corpus is downloaded or trained on. This is feasibility evidence (§5.4), not a
superiority claim.

## Local first

The same training runs locally on your RTX 3050 (already verified: cuda, 99% util,
63 °C max, 749.87 MB VRAM peak). Colab is an alternative GPU source, not a
replacement; prefer local when the RTX 3050 is available and within the 80 °C cap.
