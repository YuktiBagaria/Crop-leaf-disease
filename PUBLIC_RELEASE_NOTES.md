# Public release notes — REVIEWER_CHANGES.md item 6

Staged locally only. Nothing has been pushed, `git init`'d, or deleted.
This document lists findings; items below are marked **DECIDED** once you
confirmed a call, otherwise still open. Excluded files remain on disk
untouched — `.gitignore` only controls what would be committed.

## Decisions confirmed and applied

1. **REVIEWER_CHANGES.md / CLAUDE.md stay excluded** — confirmed, not
   publishing pre-camera-ready reviewer content. (Item 1 below.)
2. **`resnet50_baseline.keras` excluded, not LFS'd** — README now notes
   it can be regenerated via `train_resnet50.py` (~14 min). (Item 5
   below.)
3. **LICENSE added — MIT.** Copyright holder line uses a placeholder
   (`[Author Name(s)]`) since I don't have your legal name/institution
   on record — fill that in before publishing.
4. **`CITATION.md` added** with a BibTeX stub, paper marked accepted at
   CIARP 2026, placeholders for author names/DOI/pages.
5. **`training_notebook.ipynb` renamed to `training_notebook.ipynb`**, all
   references updated (`train_and_evaluate.py`'s docstring, this file).
6. **README's Dataset section now cites the exact Roboflow export
   timestamp** from `README.roboflow.txt` for traceability.

Everything below this point is the original findings writeup from the
first pass, updated in place where a decision landed.

---

## 1. Most important flag: confidentiality, not cleanliness

**`REVIEWER_CHANGES.md` and `CLAUDE.md` should almost certainly NOT go
into the public repo, and this is a policy question, not a tidiness one.**

- `REVIEWER_CHANGES.md` is literally titled "Reviewer-Requested Revisions
  — CIARP 2026, Paper #55" and quotes reviewer feedback verbatim,
  including the paper's status ("weak accept, conditional") and the
  submission deadline. Publishing this before the camera-ready is
  accepted/published risks conflicting with CIARP/Springer's review
  confidentiality policy — reviewer comments and conditional-acceptance
  status are normally treated as confidential between authors, reviewers,
  and the venue, not something to post publicly mid-process.
- `CLAUDE.md` references the same paper status/deadline and describes
  internal workflow instructions for this AI-assisted development
  process — lower stakes than the reviewer file, but still not something
  I'd assume is meant for a public academic repo without you confirming.

**DECIDED: excluded via `.gitignore`, confirmed.** Not publishing
pre-camera-ready reviewer content.

**Follow-on issue this creates:** `reviewer_analysis/*.md` files (the
class-imbalance writeup and the architecture-diagram README) cite
"REVIEWER_CHANGES.md item 5" / "item 2" / "Section 3.2" by name in their
prose. If `REVIEWER_CHANGES.md` itself is excluded, those citations
become dangling references to a file public readers can't see — which
both looks odd and still hints that there's reviewer-facing material
behind the scenes. I have not rewritten those citations myself (that's
an editorial call, not a technical one) — flagging it so you can decide
whether to reword them, keep them as internal-only docs, or reconsider
publishing `REVIEWER_CHANGES.md` after all once the paper is out.

---

## 2. `paper_model.keras` (item 1) — done

Copied from `checkpoints/best_model_epoch13_valacc0.9608.keras`
(md5-verified identical, original untouched). This is the file the
README and eval instructions point to below.

---

## 3. `requirements.txt` / `environment.yml` (item 2) — done, with a caveat you need to act on

The working environment (`rocm_env/rocm_env`) is a **shared environment
across multiple unrelated projects** on this machine — its full
`pip freeze` includes ~150 packages (torch/torchvision/transformers,
Real-ESRGAN, GFPGAN, BasicSR, LPIPS, albumentations, etc.) that this
repo's code never imports. I did not dump the full freeze; I built a
minimal `requirements.txt`/`environment.yml` from what `train_and_evaluate.py`,
`bench_common.py`, `train_mobilenetv3.py`, `train_resnet50.py`,
`extend_mobilenetv3.py`, `bench_report.py`, and `training_notebook.ipynb` actually
import: `tensorflow_rocm` (see below), `keras==3.11.1`, `numpy==2.0.2`,
`pandas==2.3.1`, `matplotlib==3.10.5`, `seaborn==0.13.2`,
`opencv-python==4.12.0.88`, `scikit-learn==1.7.1`.

**The caveat:** `tensorflow_rocm==2.20.0.dev0+selfbuilt` is a self-built
package, not published on PyPI. `pip install -r requirements.txt` as
written will fail on that line — I've commented it out and left a loud
`[TODO: repo owner]` note in both files, because I don't have the actual
build recipe you used (ROCm version, build flags, which TF commit) to
document it accurately. **You need to fill this in** — either the build
steps themselves, or a link to whatever ROCm/TensorFlow build guide you
followed — before this is reproducible by anyone else. Confirmed
target: ROCm 7.2.x, tested on an AMD Radeon RX 7800 XT (gfx1101).

---

## 4. Hardcoded paths / PII (item 3) — full findings, nothing fixed except my own generated files

**Searched:** all `.py`, `.ipynb`, `.txt`, `.md`, `.csv`, `.json`, `.cfg`
files, excluding `.venv/` (already flagged for exclusion below).

- **`train_and_evaluate.py`, `bench_common.py`, `train_mobilenetv3.py`,
  `train_resnet50.py`, `extend_mobilenetv3.py`, `bench_report.py`,
  `training_notebook.ipynb`: clean.** No hardcoded absolute paths, no username,
  no secrets. `bench_common.py` derives its repo path from
  `os.path.dirname(os.path.abspath(__file__))`, which is portable.
- **`.ipynb_checkpoints/ivp-checkpoint.ipynb`** (a Jupyter autosave
  copy, not the live notebook): its cell *outputs* contain literal
  `/home/buffu/rocm_env/...` paths from old `!pip install` command
  output. This whole folder is proposed for exclusion anyway (see
  item 6 below), which resolves this without needing to edit the file.
- **My own `reviewer_analysis/architecture/architecture_dump.json`**
  originally had `"model_path": "/home/buffu/Documents/.../checkpoints/best_model_epoch13...keras"`
  baked in from this session's extraction. **I fixed this myself**
  (changed to a relative path) since it was my own artifact from this
  conversation, not something requiring your input.
- **Secrets/API keys/tokens/passwords/credentials scan: nothing found.**
  One broad-regex false positive on a base64-encoded PNG blob inside
  `.ipynb_checkpoints/final-checkpoint.ipynb` (image data coincidentally
  containing a substring the regex matched) — verified as image data,
  not a credential.
- **`.venv/pyvenv.cfg`** (inside the already-broken local venv) records
  `command = /bin/python3 -m venv /home/buffu/rocm_env/i_cannot_not_anymore.v2i.folder/.venv`
  — leaks username and an old project-folder name. Moot since `.venv/`
  is excluded regardless (see item 6).

**Nothing requiring your specific input was found** (e.g. no personal
image paths like the OOD-demo cell's `test/Grape___Leaf_blight_.../....jpg`
reference — that one's just a relative path into `test/` already, not
personally identifying, so I didn't flag it as needing a decision).

---

## 5. What NOT to include (item 4) — proposed, encoded in `.gitignore`, reversible

| Item | Size | Proposal | Why |
|---|---|---|---|
| `checkpoints/` | 846MB, 100 files | **Exclude entirely** | Near-duplicate epoch snapshots from one training run; no public value beyond what `paper_model.keras` + `reviewer_analysis/architecture/` already document. Also many individual files would be fine size-wise, but shipping 100 of them is just noise. |
| `logs/` | 8.8MB, 15 TensorBoard runs | **Exclude entirely** | These are 15 separate restarted/interrupted training sessions (confirmed earlier this session), not one clean run — TensorBoard event files are also opaque binaries, low value without the TensorBoard UI. |
| `training_log.csv` | 220 rows | **Exclude** | Concatenation of 11 restarted runs with resetting epoch numbers (confirmed earlier this session) — reading it as a single training curve gives a nonsensical zigzag. Also confirmed just now: **its own "epoch 13" row (val_accuracy 0.9642) does not even match `paper_model.keras`'s source checkpoint (val_accuracy 0.9608)** — the checkpoint came from an *earlier* of the 11 runs, not the final logged one. If you want a clean training-curve figure for the paper, that provenance would need to be tracked down first; I did not attempt that here since it's out of scope for a cleanup pass. |
| `best_model.keras` | 213MB | **Exclude** | Different architecture (Flatten-based, 11.1M params) from a separate, earlier experiment. Measured test accuracy 92.00% — 4.1 points off the paper's claim, i.e. this is not a supporting result. Also exceeds GitHub's 100MB per-file limit. |
| `final_model.keras`, `interrupted_model.keras`, `emergency_save.keras`, `model.h5` | ~9MB, ~9MB, ~3MB, ~9MB | **Exclude** | Same architecture family as `paper_model.keras` but different (more-overfit) checkpoints — 97.6%+ test accuracy, further from the paper's 96.11% claim than the actual checkpoint. Shipping these alongside `paper_model.keras` invites "which one is real" confusion. |
| `mobilenetv3_baseline_extended.keras` | 9MB | **Exclude** | Confirmed byte-identical (md5) to `mobilenetv3_baseline.keras` after this session's promotion step — pure duplicate. |
| `mobilenetv3_baseline_original_35ep.keras` | 9MB | **Exclude** | Superseded pre-promotion checkpoint, kept only as this session's audit trail; already fully documented in `bench_results/mobilenetv3_original_35ep_result.json`. |
| `mobilenetv3_baseline.keras` | 9MB | **Keep** | Actual, currently-referenced comparison-table result for item 2. |
| `resnet50_baseline.keras` | 157MB | **Exclude (DECIDED)** | Over GitHub's 100MB limit; excluded rather than LFS'd. README now documents regenerating it via `train_resnet50.py` (~14 min) if someone wants to reproduce that row. |
| `bench_results/`, `reviewer_analysis/` | 36KB, 352KB | **Keep** | Small, directly supports the paper's reported numbers, no PII (after the one fix above). |
| `.venv/` | — | **Exclude, always** | It's broken anyway (see `CLAUDE.md`'s prior finding — placeholder text files, not real binaries), and a venv should never be committed regardless of whether it works. |
| `.ipynb_checkpoints/` | — | **Exclude, always** | Standard practice for Jupyter autosave folders; also resolves the path-leak finding in item 4 above without editing that file. |
| `__pycache__/` | 16KB | **Exclude, always** | Standard Python build artifact. |
| `train/`, `valid/`, `test/` | 281MB + 35MB + 36MB | **Exclude, link instead** | See item 6 below — not a cleanliness call, a licensing/practicality one. |

**DECIDED: `resnet50_baseline.keras` (157MB, over GitHub's 100MB
per-file limit) is now excluded via `.gitignore`, not LFS'd.** The
README's "Training" section documents regenerating it with
`train_resnet50.py` (~14 minutes, per this session's actual timed runs)
for anyone who wants to reproduce that row of the comparison table.

---

## 6. Other things flagged, not silently fixed

- **`train/`, `valid/`, `test/` (352MB, 63k+ files) are not included at
  all in the staged version.** This isn't just a size call — Roboflow's
  CC BY 4.0 license permits redistribution with attribution, so
  re-hosting the images would likely be fine legally, but 63k files is
  well outside normal git-repo practice regardless. Standard academic
  practice is to link to the Roboflow dataset page (which the new
  `README.md` does) rather than re-host the raw data. Flagging in case
  you specifically want the data mirrored for long-term availability
  (Roboflow projects can occasionally be taken down or reorganized by
  their owner) — that would need a different distribution mechanism
  (e.g. Zenodo, a release asset, Git LFS) rather than plain git.
- **RESOLVED: notebook renamed** from `final 1 1.ipynb` to
  `training_notebook.ipynb`; the only reference to the old name
  (`train_and_evaluate.py`'s docstring) is updated.
- **RESOLVED: `LICENSE` added (MIT)** — but the copyright-holder line
  is a placeholder (`[Author Name(s)]`); fill in before publishing.
- **RESOLVED: `CITATION.md` added** with a BibTeX stub — author names,
  DOI, and page numbers are still placeholders pending final camera-ready
  details.
- **The Roboflow dataset's own README (`README.dataset.txt`,
  `README.roboflow.txt`) confirms CC BY 4.0** and that Roboflow's own
  pipeline (not this project's model) already applied augmentation
  (flip/shear/salt-and-pepper noise) to generate multiple versions of
  each source image before the split — earlier this session a
  train/valid/test leakage check found ~0.44% of test images have a
  near-duplicate in train/valid traceable to that. That check was only
  reported in conversation, not saved as a file anywhere in this repo —
  flagging that it exists as a finding, not pointing you to a file that
  isn't actually there. Let me know if you want it written up into
  `reviewer_analysis/` alongside the other analyses; not done here since
  it's a results question, not a release-cleanliness one.
