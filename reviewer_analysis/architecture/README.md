# Architecture diagrams — checkpoints/best_model_epoch13_valacc0.9608.keras

All three diagrams below are derived directly from loading the checkpoint
and walking `model.layers` / `layer.get_config()` / `layer.count_params()`
— not from memory of this session's earlier discussion, and not from the
paper's prose. Raw extraction: `architecture_dump.json`.

- `01_full_detail.md` — every layer, every param count, exact shapes.
- `02_block_summary.md` — one node per conv block + GAP + dense head +
  output, closer to a paper figure.
- `03_param_breakdown.md` — block-level, annotated with %-of-total params.

**Total params verified: sum of all 27 layers' `count_params()` = 729,910,
exact match to `model.count_params()`. No discrepancy.**

## Discrepancy check against the paper's Section 3.2

Claim: "4 blocks, filters 32->64->128->256, dropout 0.25/0.25/0.3/0.4/0.5"

| Claim element | Paper says | Loaded model actually has | Match? |
|---|---|---|---|
| Number of conv blocks | 4 | 4 | ✅ |
| Filter progression | 32 -> 64 -> 128 -> 256 | 32 -> 64 -> 128 -> 256 | ✅ |
| Dropout rates (in order) | 0.25 / 0.25 / 0.3 / 0.4 / 0.5 | 0.25 / 0.25 / 0.3 / 0.4 / 0.5 | ✅ |

**No discrepancy found.** All three specific claims in Section 3.2 match
the loaded checkpoint exactly.

One structural detail the prose doesn't mention either way, surfaced by
walking the actual layers rather than assumed: **Blocks 1-3 each contain
two Conv2D layers before their pooling/dropout step, but Block 4 contains
only one.** This isn't a contradiction of anything the paper currently
claims (the claim is about block count / filter progression / dropout,
which are all correct), but if a reviewer or your group looks closely at
a full-detail figure, it's the kind of thing worth being ready to explain
or worth adding a clause about in the prose (e.g. "...with the final block
using a single convolution"). Flagging rather than silently smoothing it
into the block-summary diagrams.
