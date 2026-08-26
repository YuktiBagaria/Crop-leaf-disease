# Architecture — block-level summary

Source: `checkpoints/best_model_epoch13_valacc0.9608.keras`, same extraction
as `01_full_detail.md` (see that file / `architecture_dump.json` for the raw
per-layer data this is aggregated from). Total params verified: **729,910**.

This is the version closer to what would actually fit as a paper figure —
one node per conv block plus GAP, dense head, and output.

```mermaid
flowchart TD
    IN(["Input<br/>128 x 128 x 3"])
    B1["Block 1<br/>2x Conv2D(32, 3x3) + BN + MaxPool + Dropout(0.25)<br/>128x128 -&gt; 63x63<br/>10,400 params"]
    B2["Block 2<br/>2x Conv2D(64, 3x3) + BN + MaxPool + Dropout(0.25)<br/>63x63 -&gt; 30x30<br/>55,936 params"]
    B3["Block 3<br/>2x Conv2D(128, 3x3) + BN + MaxPool + Dropout(0.3)<br/>30x30 -&gt; 14x14<br/>222,464 params"]
    B4["Block 4<br/>1x Conv2D(256, 3x3) + BN + MaxPool + Dropout(0.4)<br/>14x14 -&gt; 7x7<br/>296,192 params"]
    GAP["GlobalAveragePooling2D<br/>7x7x256 -&gt; 256<br/>0 params"]
    DH["Dense head<br/>Dense(512, relu) + BN + Dropout(0.5)<br/>133,632 params"]
    OUT(["Dense(22, softmax)<br/>output<br/>11,286 params"])

    IN --> B1 --> B2 --> B3 --> B4 --> GAP --> DH --> OUT
```

Filter progression: **32 -> 64 -> 128 -> 256**, confirmed directly from the
loaded model (matches Section 3.2's claim — see the discrepancy check in
`README.md` in this folder).

Note: Blocks 1-3 each contain **two** Conv2D layers before pooling; Block 4
has only **one**. Not a contradiction of the paper's block-count/filter
claims, but worth knowing if the group wants the figure's node text to be
precise about internal block structure.

Verified total: 10,400 (B1) + 55,936 (B2) + 222,464 (B3) + 296,192 (B4) +
0 (GAP) + 133,632 (dense head, Dense-512+BN+Dropout only) + 11,286
(output layer) = **729,910**, matching `model.count_params()` exactly.
See `03_param_breakdown.md` for the same numbers with %-of-total.
