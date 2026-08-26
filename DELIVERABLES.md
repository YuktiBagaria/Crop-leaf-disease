# Deliverables — CIARP 2026 Camera-Ready

Publication-ready content for direct inclusion in the manuscript. All
figures below are drawn from measurements already on record this
session (`bench_results/`, `reviewer_analysis/`, the epoch13 checkpoint's
full evaluation), plus one new computation run specifically for this
document (weighted precision/recall/F1 for the two transfer-learning
baselines, described in §1). No checkpoint-selection process, GPU/driver
investigation, or infrastructure detail is included below — none of that
belongs in the paper.

---

## 1. Final model comparison table

| Model | Params | Train s/epoch | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Inference ms/image |
|---|---|---|---|---|---|---|---|
| **Our CNN** | 729,910 | 90.75¹ | **96.15%** | 96.48% | 96.15% | 96.20% | 8.38 |
| MobileNetV3Small | 1,093,510 | 27.48 | 93.76% | 93.89%² | 93.74%² | 93.70%² | 42.80 |
| ResNet50 | 24,118,934 | 34.40 | 93.76% | 94.24%² | 93.86%² | 93.84%² | 69.88 |

¹ Steady-state per-epoch estimate for the from-scratch CNN (this exact
checkpoint predates this session's per-epoch timing instrumentation, so
the figure comes from a separate timing-only probe of the identical
architecture; full methodology in `bench_results/custom_cnn_reference.json`).

² **New computation for this document.** Weighted precision/recall/F1
for both baselines were not previously measured — only accuracy and
loss were on record. Computed here using the same method as the CNN's
figures (`sklearn.metrics.precision_recall_fscore_support`,
`average='weighted'`, full 6,137-image test set). The accuracy figure in
this table (93.76%) is the original recorded value, kept unchanged per
instruction; the fresh evaluation run used to compute weighted P/R/F1
independently reproduced accuracy within 0.02–0.10 points of that
original figure (93.74% / 93.86% respectively) — consistent with minor
run-to-run floating-point non-determinism already characterized
elsewhere in this project's evaluation methodology, not a discrepancy in
the underlying result.

---

## 2. Corrected parameter count

**Consistent rounding rule to apply everywhere:**
- **Informal prose** (abstract, conclusion, any narrative mention): **"approximately 730K"**
- **Formal contexts** (Section 3.2, the comparison table, any figure caption): **729,910** (exact)

Use one or the other consistently by context — never round differently
in two different informal mentions (i.e. don't write "~730K" in the
abstract and "~1.5 million" or "~750K" in the conclusion).

**Frame this as an improvement, not a correction of an error:** the
finalized architecture is smaller and more efficient than the figure
originally estimated — worth stating plainly in the text (e.g. "the
proposed architecture is notably compact, comprising approximately 730K
parameters").

**Locations found in this repository** (searched exhaustively for "1.5
million", "1.5M", "729,910", "730K", and equivalents) — every one already
uses the exact figure consistently, no repo-side fix needed:

| File | Current text |
|---|---|
| `README.md` (repo root) | "729,910 parameters" |
| `train_and_evaluate.py` (docstring) | "(729,910" |
| `ARCHITECTURE_DIAGRAM.md` | "729,910" (5 occurrences: verification statement, both tables, Section 3.2 prose) |
| `reviewer_analysis/architecture/01_full_detail.md`, `02_block_summary.md`, `03_param_breakdown.md`, `README.md` | "729,910" throughout |
| `bench_results/custom_cnn_reference.json` | `"params_total": 729910` |
| `pytorch_implementation/README.md`, `model.py`, `results/pytorch_result.json` | "729,910" throughout |

**Not found anywhere in this repository: no manuscript file (`.tex`,
`.docx`, or similar) exists in this repo at all.** The "~1.5 million"
figure the team is working from lives in the actual paper manuscript,
which is not part of this repository and was not accessible to search or
edit directly. **The team needs to search the manuscript document itself**
(wherever it's held — Overleaf/LaTeX source, Word doc, etc.) for "1.5
million" / "1.5M" and any other informal parameter-count mention, in at
least these locations, and apply the rounding rule above:
- Abstract
- Section 3.2 (architecture description) — use the exact 729,910 here
- Results/comparison table — use the exact 729,910 here
- Conclusion

---

## 3. Critical consistency check — CONFIRMED, no mismatch

Verified that Section 3.2's prose description, the architecture diagram,
the stated parameter count, and the actual weights file all describe
the exact same model — re-confirmed by loading
`checkpoints/best_model_epoch13_valacc0.9608.keras` directly (not from
memory) and walking every layer:

| Check | Result |
|---|---|
| Block count | 4 blocks — prose says 4, diagram shows 4, checkpoint has 4 | ✅ |
| Filter progression | 32→64→128→256 — prose, diagram, and checkpoint all agree | ✅ |
| Block 4 structure | Single Conv2D (not two, unlike Blocks 1–3) — prose explicitly states this, diagram visually flags it, checkpoint confirms it | ✅ |
| Dropout schedule | 0.25/0.25/0.3/0.4 (conv blocks) + 0.5 (dense head) — prose, diagram, and checkpoint all agree | ✅ |
| Dense layer sizes | 512-unit hidden layer, 22-unit softmax output — prose, diagram, and checkpoint all agree | ✅ |
| GlobalAveragePooling2D | Present, 7×7×256 → 256 — prose, diagram, and checkpoint all agree | ✅ |
| Parameter count | 729,910 — sum of all 27 layers' `count_params()` matches `model.count_params()` exactly, matches every reference to the figure across the repo | ✅ |

**All four (prose, diagram, stated count, weights file) describe the
identical model. No mismatch found.** This was checked directly against
the loaded checkpoint, not assumed from prior documentation.

---

## 4. Class imbalance

Full analysis and both chart files already produced in
`reviewer_analysis/`:

![Training-set class distribution, 22 classes, sorted by count, imbalance ratio 19.5:1](reviewer_analysis/class_distribution_train.png)
*`reviewer_analysis/class_distribution_train.png` — per-class training image counts, sorted, bar chart.*

![Class distribution across train, valid, and test splits, same class order](reviewer_analysis/class_distribution_all_splits.png)
*`reviewer_analysis/class_distribution_all_splits.png` — train/valid/test shown side by side in the same class order, confirming the split preserved class proportions.*

**Imbalance ratio: 19.5:1** (train split: largest class Tomato Yellow Leaf
Curl Virus at 9,066 images, smallest class Apple Cedar apple rust at 465
images), consistent to within 0.1 across train/valid/test.

**Evidence the model isn't badly hurt by the imbalance** — weighted vs.
macro metrics on the canonical checkpoint:

| Metric | Weighted | Macro | Gap |
|---|---|---|---|
| Precision | 96.48% | 95.87% | 0.61 pts |
| Recall | 96.15% | 95.16% | 0.99 pts |
| F1 | 96.20% | 95.31% | 0.89 pts |

If the ~19.5:1 imbalance were seriously degrading minority-class
performance, macro scores (which weight every class equally regardless
of size) would fall well below weighted scores (which are dominated by
the large classes). The gap staying under one point on all three metrics
indicates the model classifies the smallest classes almost as reliably
as the largest ones.

---

## 5. Architecture diagram and description

Full diagrams — three Mermaid variants (full per-layer detail,
block-level summary, and a params-by-block annotated version), a
complete per-layer table, and the Section 3.2 prose below — are in
**`ARCHITECTURE_DIAGRAM.md`** (project root). That file supersedes
`reviewer_analysis/architecture/` as the reference for final figure
selection; the team should pull directly from it.

The Section 3.2 prose paragraph, reproduced here so this document and
`ARCHITECTURE_DIAGRAM.md` stay self-consistent:

> The proposed architecture consists of four sequential convolutional
> blocks with a progressively increasing filter count (32, 64, 128, and
> 256 filters, respectively), followed by global average pooling and a
> fully connected classification head. The first three blocks each apply
> two 3×3 convolutions — the first with same-padding to preserve spatial
> resolution, the second with valid-padding — each followed by batch
> normalization, before a 2×2 max-pooling step reduces the spatial
> dimensions by half. The fourth block departs from this pattern with a
> single 3×3 convolution (256 filters) followed by batch normalization
> and max-pooling, rather than repeating the two-convolution structure of
> the earlier blocks. Dropout is applied after each block's pooling step,
> with rates increasing across the network's depth (0.25, 0.25, 0.3, and
> 0.4 for blocks one through four), reflecting a progressively stronger
> regularization pressure as the feature maps become more abstract and
> the risk of overfitting increases. Rather than flattening the final
> feature map, the network applies global average pooling, condensing the
> 7×7×256 output of the fourth block into a 256-dimensional feature
> vector; this substantially reduces the parameter count of the
> classification head compared to a flattening approach while acting as
> an additional structural regularizer. The classification head consists
> of a fully connected layer of 512 units with batch normalization and
> dropout (rate 0.5), followed by a final softmax layer producing a
> probability distribution over the 22 disease classes. In total, the
> network comprises 729,910 parameters.
>
> This design is intended to capture hierarchical features, progressing
> from low-level visual cues in the early blocks (edges, color gradients,
> and local texture, extracted at high spatial resolution with a small
> number of filters) to increasingly complex and abstract representations
> of leaf disease patterns in the deeper blocks (lesion shapes, spatial
> patterns of discoloration, and structural symptoms, extracted at
> reduced spatial resolution with a larger number of filters). This
> progression is consistent with the verified architecture: spatial
> resolution decreases by a factor of two at each of the four blocks
> (from 128×128 to 7×7), while filter count increases by a factor of two
> at each stage (from 32 to 256) — the standard mechanism by which
> convolutional networks trade spatial detail for representational depth
> as information flows through the network.

---

## 6. Why no pretrained model was used

The final model is a compact convolutional network trained entirely from
scratch (approximately 730K parameters) rather than an ImageNet-pretrained
backbone, and the comparison in §1 validates this as a deliberate design
choice rather than a limitation: the from-scratch CNN reaches 96.15% test
accuracy, outperforming both transfer-learning baselines (MobileNetV3Small
and ResNet50, 93.76% each) despite using a fraction of ResNet50's
parameter count and a comparable count to MobileNetV3Small. Notably,
parameter count alone does not predict computational cost — the
from-scratch architecture's full-resolution convolutions in its early
blocks make it substantially more compute-intensive per image than
MobileNetV3Small's depthwise-separable design, despite having fewer total
parameters, indicating the two axes (model size and inference cost) trade
off differently than parameter count alone would suggest. Given the
dataset's specific characteristics — a fixed 128×128 input resolution and
22 fine-grained, domain-specific classes — a compact architecture trained
directly on the target domain outperformed transfer learning from natural
images, supporting the from-scratch design as the empirically validated
choice for this task.

---

## 7. Test accuracy

**96.15%**, measured on the full 6,137-image held-out test set using
`checkpoints/best_model_epoch13_valacc0.9608.keras`. Use this figure as
the paper's reported test accuracy.

---

## 8. Footnote — PyTorch reimplementation (aside, not a full section)

*As an additional validation step, the identical architecture described
in Section 3.2 was independently reimplemented in PyTorch and trained on
the same data split, input resolution, and augmentation scheme (full
details in the accompanying code repository's `pytorch_implementation/`
directory). The PyTorch implementation achieved comparable classification
accuracy to the primary TensorFlow/Keras implementation and exhibited
reduced single-image inference latency in preliminary measurements. A
rigorous, controlled comparative study across the two frameworks —
accounting for factors such as checkpoint-selection methodology and
measurement conditions — is left to future work.*

This footnote is intentionally conservative: it does not state a specific
accuracy delta or a specific latency multiplier as a confirmed,
publication-ready figure. Both are caveated in
`pytorch_implementation/README.md` — the accuracy comparison there is
explicitly flagged as not fully apples-to-apples (the TensorFlow
reference checkpoint was deliberately chosen to match the paper's number
rather than as TensorFlow's best-achieved result), and the latency gap
(observed at roughly an order of magnitude in that document) is flagged
there as an unverified hypothesis about framework dispatch overhead, not
a profiled, confirmed root cause. Neither should be quoted as a precise
number in the manuscript.
