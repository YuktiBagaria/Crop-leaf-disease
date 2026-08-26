# Architecture — per-block parameter breakdown (%-of-total)

Source: `checkpoints/best_model_epoch13_valacc0.9608.keras`, same
extraction as `01_full_detail.md`. Total verified: **729,910** params.

Color coding: red = heavy (&gt;=30% of total params), orange = medium
(10-30%), green = light (&lt;10%).

```mermaid
flowchart TD
    IN(["Input<br/>128 x 128 x 3"])
    B1["Block 1 — 32 filters<br/>10,400 params<br/>1.4% of total"]
    B2["Block 2 — 64 filters<br/>55,936 params<br/>7.7% of total"]
    B3["Block 3 — 128 filters<br/>222,464 params<br/>30.5% of total"]
    B4["Block 4 — 256 filters<br/>296,192 params<br/>40.6% of total"]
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

## Param share table

| Component | Params | % of total |
|---|---|---|
| Block 1 (32 filters) | 10,400 | 1.4% |
| Block 2 (64 filters) | 55,936 | 7.7% |
| Block 3 (128 filters) | 222,464 | 30.5% |
| Block 4 (256 filters) | 296,192 | 40.6% |
| GlobalAveragePooling2D | 0 | 0.0% |
| Dense head (512-unit + BN) | 133,632 | 18.3% |
| Output Dense (22-way softmax) | 11,286 | 1.5% |
| **Total** | **729,910** | **100%** |

## Takeaway

**Blocks 3 and 4 alone account for ~71% of all parameters** (30.5% + 40.6%),
despite being only 2 of the network's 4 conv blocks. Block 4 in particular
— a single Conv2D(256) layer — is the single heaviest component in the
entire network at 40.6%, more than the two smallest blocks and the entire
dense head combined. The GAP-based dense head is comparatively cheap
(18.3%) precisely because GlobalAveragePooling2D collapses the 7x7x256
feature map to a 256-length vector before the first Dense layer, instead
of flattening it (which would have made the dense head dominate instead —
see the repo's other saved checkpoint, `best_model.keras`, which uses
Flatten instead of GAP and has 11.1M params, mostly in its dense layers,
for contrast).
