# Source, data and licensing notice

SPDX-License-Identifier: CC-BY-4.0

This repository combines original research documents, generated technical specifications, user-supplied source files, third-party research references, and training-pilot artifacts. Since commit 039d8bee the repository uses a two-part licence matrix instead of a single repository-wide licence; see `LICENSE-CODE` and `LICENSE-DOCS` and the summary below. Do not assume that every included file is available for unrestricted reuse.

## Licence matrix

- **Code** (project-authored Python, YAML schemas, workflows, scripts, including everything under `experiments/` and any future `src/`): MIT, see `LICENSE-CODE`.
- **Project-authored documentation** (Markdown/text documents under `docs/`, `history/`, `experiments/*/`, and root-level project documents): CC BY 4.0, see `LICENSE-DOCS`.
- **Excluded from both licences**: `inputs/` (user-supplied source material), third-party material quoted, cited, transcribed, or archived anywhere in the repository, and any historical archive content whose internal notices declare other terms. Such material remains under its own licences and terms; a citation is not a licence grant.

## User-supplied inputs

- `inputs/v2_baseline.txt` and `inputs/ideas20_full_compilation.zip` were supplied by the project owner. Their inclusion here does not grant third-party redistribution rights beyond the owner's rights in those materials.
- Historical research ZIPs under `inputs/` and `history/` are preserved for continuity; respect the licensing/provenance notices inside each archive.

## Dataset excerpt

The v9 pilot's `tinyshakespeare_30k.txt` is a 29,926-byte excerpt retrieved from `karpathy/char-rnn`, path `data/tinyshakespeare/input.txt`, Git blob SHA `7dcb3a2d4cc3b48b6283dd46870bfeb78f88aac9`. The source repository metadata available during the experiment did not declare a licence. Shakespeare's underlying works are public domain, but this does not by itself establish rights to a particular transcription, compilation or distribution. Its status remains `pending_exploratory_only`.

Do not use the bundled excerpt for official or commercial training until the exact source/transcription rights are independently reviewed and the allowed uses are recorded.

## Research references

The architecture specifications cite external papers, technical reports and code repositories. Those materials remain subject to their respective licences and terms. A citation is not a licence grant.

## Code

Project-authored code is now licensed under MIT via `LICENSE-CODE`; this supersedes the earlier statement that no blanket code licence was added. The v9 training scripts and tests remain preserved as historical project artifacts, and their recorded SHA-256 provenance values (for example in `results/pilot_results.json` and the pilot reports) continue to refer to the exact historical file revisions that produced those runs. Before redistributing anything, still check the licence matrix above and the exclusions in `LICENSE-CODE`, `LICENSE-DOCS`, and this notice.

## Third-party packages

The following third-party packages are distributed with this project (as pinned in `requirements.lock.txt`). Each package remains under its own licence; inclusion here is attribution, not a licence grant. Licence conformance for these packages is enforced by the EN-1 licence matrix CI check (see `lab/licence_matrix.py`).

- colorama (BSD License)
- filelock (BSD License)
- fsspec (BSD License)
- iniconfig (MIT)
- Jinja2 (BSD License)
- MarkupSafe (BSD License)
- mpmath (BSD License)
- networkx (BSD License)
- numpy (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0)
- packaging (BSD License)
- pluggy (MIT)
- Pygments (BSD License)
- pytest (MIT)
- setuptools (MIT License)
- sympy (BSD License)
- torch (Apache-2.0 AND ... WITH LLVM-exception AND ...)
- typing_extensions (PSF-2.0 / MIT)
