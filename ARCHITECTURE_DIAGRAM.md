# Architecture Diagram — Consolidated Reference

**Source of truth:** `checkpoints/best_model_epoch13_valacc0.9608.keras`
(confirmed canonical model — team-finalized). Every number on this page
was derived by loading that exact checkpoint and walking `model.layers`
/ `layer.get_config()` / `layer.count_params()` directly — re-verified
fresh for this document, not carried over from memory or from the
paper's prose. Raw extraction available on request (same method as
`reviewer_analysis/architecture/architecture_dump.json`, not duplicated
here).

This file is separate from and does not modify `reviewer_analysis/architecture/`
(01/02/03 + README there are untouched). This is the more complete,
single-document version for the team's final trim decision.

**Verification: sum of all 27 layers' `count_params()` = 729,910, exact
match to `model.count_params()`. No discrepancy found.**

---

## Contents

1. [Diagram A — Full detail](#diagram-a--full-detail-every-layer)
2. [Diagram B — Block-level summary](#diagram-b--block-level-summary)
3. [Diagram C — Params-by-block, annotated](#diagram-c--params-by-block-annotated)
4. [Full per-layer table](#full-per-layer-table)
5. [Block 4 asymmetry — explicit note](#block-4-asymmetry)
6. [Section 3.2 prose — ready to drop in](#section-32-prose--ready-to-drop-in)

---

## Diagram A — Full detail, every layer

```mermaid
flowchart TD
    IN(["Input<br/>128x128x3"])

    subgraph B1["BLOCK 1 — 32 filters (2 Conv2D layers)"]
        direction TB
        L0["Conv2D<br/>32 filters, 3x3, same, relu<br/>out: 128x128x32<br/>896 params"]
        L1["BatchNormalization<br/>out: 128x128x32<br/>128 params"]
        L2["Conv2D<br/>32 filters, 3x3, valid, relu<br/>out: 126x126x32<br/>9,248 params"]
        L3["BatchNormalization<br/>out: 126x126x32<br/>128 params"]
        L4["MaxPooling2D<br/>2x2, stride 2<br/>out: 63x63x32<br/>0 params"]
        L5["Dropout<br/>rate = 0.25<br/>out: 63x63x32<br/>0 params"]
        L0 --> L1 --> L2 --> L3 --> L4 --> L5
    end

    subgraph B2["BLOCK 2 — 64 filters (2 Conv2D layers)"]
        direction TB
        L6["Conv2D<br/>64 filters, 3x3, same, relu<br/>out: 63x63x64<br/>18,496 params"]
        L7["BatchNormalization<br/>out: 63x63x64<br/>256 params"]
        L8["Conv2D<br/>64 filters, 3x3, valid, relu<br/>out: 61x61x64<br/>36,928 params"]
        L9["BatchNormalization<br/>out: 61x61x64<br/>256 params"]
        L10["MaxPooling2D<br/>2x2, stride 2<br/>out: 30x30x64<br/>0 params"]
        L11["Dropout<br/>rate = 0.25<br/>out: 30x30x64<br/>0 params"]
        L6 --> L7 --> L8 --> L9 --> L10 --> L11
    end

    subgraph B3["BLOCK 3 — 128 filters (2 Conv2D layers)"]
        direction TB
        L12["Conv2D<br/>128 filters, 3x3, same, relu<br/>out: 30x30x128<br/>73,856 params"]
        L13["BatchNormalization<br/>out: 30x30x128<br/>512 params"]
        L14["Conv2D<br/>128 filters, 3x3, valid, relu<br/>out: 28x28x128<br/>147,584 params"]
        L15["BatchNormalization<br/>out: 28x28x128<br/>512 params"]
        L16["MaxPooling2D<br/>2x2, stride 2<br/>out: 14x14x128<br/>0 params"]
        L17["Dropout<br/>rate = 0.3<br/>out: 14x14x128<br/>0 params"]
        L12 --> L13 --> L14 --> L15 --> L16 --> L17
    end

    subgraph B4["BLOCK 4 — 256 filters (1 Conv2D layer ONLY — asymmetric vs Blocks 1-3, see note below)"]
        direction TB
        L18["Conv2D<br/>256 filters, 3x3, same, relu<br/>out: 14x14x256<br/>295,168 params"]
        L19["BatchNormalization<br/>out: 14x14x256<br/>1,024 params"]
        L20["MaxPooling2D<br/>2x2, stride 2<br/>out: 7x7x256<br/>0 params"]
        L21["Dropout<br/>rate = 0.4<br/>out: 7x7x256<br/>0 params"]
        L18 --> L19 --> L20 --> L21
    end

    L22["GlobalAveragePooling2D<br/>7x7x256 -&gt; 256<br/>0 params"]

    subgraph DH["DENSE HEAD"]
        direction TB
        L23["Dense<br/>512 units, relu<br/>131,584 params"]
        L24["BatchNormalization<br/>2,048 params"]
        L25["Dropout<br/>rate = 0.5<br/>0 params"]
        L23 --> L24 --> L25
    end

    L26["Dense (output)<br/>22 units, softmax<br/>11,286 params"]

    IN --> L0
    L5 --> L6
    L11 --> L12
    L17 --> L18
    L21 --> L22
    L22 --> L23
    L25 --> L26

    classDef blockAsym fill:#fff3cd,stroke:#997404,stroke-width:2px
    class B4 blockAsym
```

---

## Diagram B — Block-level summary

Closer to what would fit as a paper figure. Block 4 shown with a visibly
different internal structure (single conv) rather than smoothed to look
like the others.

```mermaid
flowchart TD
    IN(["Input<br/>128 x 128 x 3"])
    B1["BLOCK 1 — 32 filters<br/>2x Conv2D(32,3x3) + BN + MaxPool + Dropout(0.25)<br/>128x128 -&gt; 63x63<br/>10,400 params"]
    B2["BLOCK 2 — 64 filters<br/>2x Conv2D(64,3x3) + BN + MaxPool + Dropout(0.25)<br/>63x63 -&gt; 30x30<br/>55,936 params"]
    B3["BLOCK 3 — 128 filters<br/>2x Conv2D(128,3x3) + BN + MaxPool + Dropout(0.3)<br/>30x30 -&gt; 14x14<br/>222,464 params"]
    B4["BLOCK 4 — 256 filters<br/>1x Conv2D(256,3x3) + BN + MaxPool + Dropout(0.4)<br/>&lt;&lt; SINGLE CONV, not double &gt;&gt;<br/>14x14 -&gt; 7x7<br/>296,192 params"]
    GAP["GlobalAveragePooling2D<br/>7x7x256 -&gt; 256<br/>0 params"]
    DH["Dense head<br/>Dense(512, relu) + BN + Dropout(0.5)<br/>133,632 params"]
    OUT(["Dense(22, softmax)<br/>output<br/>11,286 params"])

    IN --> B1 --> B2 --> B3 --> B4 --> GAP --> DH --> OUT

    classDef blockAsym fill:#fff3cd,stroke:#997404,stroke-width:2px
    class B4 blockAsym
```

Filter progression: **32 → 64 → 128 → 256**, confirmed directly from the
loaded checkpoint.

---

## Diagram C — Params-by-block, annotated

```mermaid
flowchart TD
    IN(["Input<br/>128 x 128 x 3"])
    B1["Block 1 — 32 filters<br/>10,400 params<br/>1.4% of total"]
    B2["Block 2 — 64 filters<br/>55,936 params<br/>7.7% of total"]
    B3["Block 3 — 128 filters<br/>222,464 params<br/>30.5% of total"]
    B4["Block 4 — 256 filters (single conv)<br/>296,192 params<br/>40.6% of total"]
    GAP["GlobalAveragePooling2D<br/>0 params<br/>0.0% of total"]
    DH["Dense head (512, relu) + BN + Dropout(0.5)<br/>133,632 params<br/>18.3% of total"]
    OUT(["Output Dense(22, softmax)<br/>11,286 params<br/>1.5% of total"])

    IN --> B1 --> B2 --> B3 --> B4 --> GAP --> DH --> OUT

    classDef heavy fill:#f28b82,stroke:#a50e0e,color:#000
    classDef medium fill:#fdd663,stroke:#b06000,color:#000
    classDef light fill:#ccff90,stroke:#0d652d,color:#000
    classDef zero fill:#eeeeee,stroke:#666666,color:#000

    class B1 light
    class B2 light
    class B3 heavy
    class B4 heavy
    class GAP zero
    class DH medium
    class OUT light
```

| Component | Params | % of total |
|---|---|---|
| Block 1 (32 filters) | 10,400 | 1.4% |
| Block 2 (64 filters) | 55,936 | 7.7% |
| Block 3 (128 filters) | 222,464 | 30.5% |
| Block 4 (256 filters, single conv) | 296,192 | 40.6% |
| GlobalAveragePooling2D | 0 | 0.0% |
| Dense head (512-unit + BN) | 133,632 | 18.3% |
| Output Dense (22-way softmax) | 11,286 | 1.5% |
| **Total** | **729,910** | **100%** |

**Blocks 3 and 4 together account for ~71% of all parameters**, despite
being only 2 of the network's 4 blocks. Block 4's single Conv2D(256)
layer alone is the single heaviest component in the network (40.6%) —
more than the entire dense head.

---

## Full per-layer table

| # | Layer | Type | Output shape | Kernel/Pool | Filters/Units | Padding | Dropout | Params |
|---|---|---|---|---|---|---|---|---|
| 0 | conv2d | Conv2D | 128×128×32 | 3×3 | 32 | same | — | 896 |
| 1 | batch_normalization | BatchNormalization | 128×128×32 | — | — | — | — | 128 |
| 2 | conv2d_1 | Conv2D | 126×126×32 | 3×3 | 32 | valid | — | 9,248 |
| 3 | batch_normalization_1 | BatchNormalization | 126×126×32 | — | — | — | — | 128 |
| 4 | max_pooling2d | MaxPooling2D | 63×63×32 | 2×2 | — | — | — | 0 |
| 5 | dropout | Dropout | 63×63×32 | — | — | — | 0.25 | 0 |
| 6 | conv2d_2 | Conv2D | 63×63×64 | 3×3 | 64 | same | — | 18,496 |
| 7 | batch_normalization_2 | BatchNormalization | 63×63×64 | — | — | — | — | 256 |
| 8 | conv2d_3 | Conv2D | 61×61×64 | 3×3 | 64 | valid | — | 36,928 |
| 9 | batch_normalization_3 | BatchNormalization | 61×61×64 | — | — | — | — | 256 |
| 10 | max_pooling2d_1 | MaxPooling2D | 30×30×64 | 2×2 | — | — | — | 0 |
| 11 | dropout_1 | Dropout | 30×30×64 | — | — | — | 0.25 | 0 |
| 12 | conv2d_4 | Conv2D | 30×30×128 | 3×3 | 128 | same | — | 73,856 |
| 13 | batch_normalization_4 | BatchNormalization | 30×30×128 | — | — | — | — | 512 |
| 14 | conv2d_5 | Conv2D | 28×28×128 | 3×3 | 128 | valid | — | 147,584 |
| 15 | batch_normalization_5 | BatchNormalization | 28×28×128 | — | — | — | — | 512 |
| 16 | max_pooling2d_2 | MaxPooling2D | 14×14×128 | 2×2 | — | — | — | 0 |
| 17 | dropout_2 | Dropout | 14×14×128 | — | — | — | 0.3 | 0 |
| 18 | conv2d_6 | Conv2D | 14×14×256 | 3×3 | 256 | same | — | 295,168 |
| 19 | batch_normalization_6 | BatchNormalization | 14×14×256 | — | — | — | — | 1,024 |
| 20 | max_pooling2d_3 | MaxPooling2D | 7×7×256 | 2×2 | — | — | — | 0 |
| 21 | dropout_3 | Dropout | 7×7×256 | — | — | — | 0.4 | 0 |
| 22 | global_average_pooling2d | GlobalAveragePooling2D | 256 | — | — | — | — | 0 |
| 23 | dense | Dense | 512 | — | 512 | — | — | 131,584 |
| 24 | batch_normalization_7 | BatchNormalization | 512 | — | — | — | — | 2,048 |
| 25 | dropout_4 | Dropout | 512 | — | — | — | 0.5 | 0 |
| 26 | dense_1 | Dense (softmax output) | 22 | — | 22 | — | — | 11,286 |

**Total: 729,910.** Verified as the exact sum of every row above,
matching `model.count_params()` on the loaded checkpoint with no
discrepancy. All Conv2D layers: kernel (3,3), stride (1,1), relu
activation. All BatchNormalization layers: momentum=0.99, epsilon=0.001
(Keras defaults). All MaxPooling2D layers: pool_size (2,2), stride (2,2).

---

## Block 4 asymmetry

Per the team's note, made explicit rather than smoothed over: **Blocks 1,
2, and 3 each contain two Conv2D layers before their pooling/dropout
step (layers 0+2, 6+8, 12+14). Block 4 contains only one** (layer 18).
This is a real, verified structural feature of the checkpoint — not a
simplification artifact of this diagram. It's flagged with a distinct
color/border in Diagrams A and B above rather than drawn identically to
Blocks 1–3.

---

## Section 3.2 prose — ready to drop in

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

**Consistency check (explicitly requested):** the paper's existing
"hierarchical features, from low-level features to complex leaf
patterns" framing is **consistent with what this architecture actually
does** — confirmed directly against the verified layer-by-layer
structure above, not assumed. The filter-count doubling paired with
resolution-halving at every block is the standard, well-established
mechanism for this kind of hierarchical feature extraction; nothing in
the loaded checkpoint contradicts the claim. The one caveat worth the
team's attention: the rationale as commonly stated implies a uniform
block structure, and the prose paragraph above now explicitly
acknowledges Block 4's single-convolution asymmetry rather than
implying all four blocks are structurally identical — reviewers who
compare the prose against a full-detail figure (Diagram A) would
otherwise notice the mismatch themselves.
