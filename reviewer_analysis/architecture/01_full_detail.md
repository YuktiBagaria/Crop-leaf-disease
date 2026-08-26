# Architecture — full layer detail

Source: `checkpoints/best_model_epoch13_valacc0.9608.keras`, loaded directly
and walked via `model.layers` / `layer.get_config()` / `layer.count_params()`
(see `reviewer_analysis/architecture/architecture_dump.json` for the raw
extraction). Not derived from memory or from the paper's prose.

**Verification:** sum of `layer.count_params()` across all 27 layers =
**729,910**, which matches `model.count_params()` exactly (`Match: True`).
No discrepancy.

```mermaid
flowchart TD
    IN(["Input<br/>128x128x3"])

    subgraph B1["Block 1 — 32 filters"]
        direction TB
        L0["Conv2D<br/>32 filters, 3x3, same, relu<br/>out: 128x128x32<br/>896 params"]
        L1["BatchNormalization<br/>out: 128x128x32<br/>128 params"]
        L2["Conv2D<br/>32 filters, 3x3, valid, relu<br/>out: 126x126x32<br/>9,248 params"]
        L3["BatchNormalization<br/>out: 126x126x32<br/>128 params"]
        L4["MaxPooling2D<br/>pool 2x2, stride 2<br/>out: 63x63x32<br/>0 params"]
        L5["Dropout<br/>rate = 0.25<br/>out: 63x63x32<br/>0 params"]
        L0 --> L1 --> L2 --> L3 --> L4 --> L5
    end

    subgraph B2["Block 2 — 64 filters"]
        direction TB
        L6["Conv2D<br/>64 filters, 3x3, same, relu<br/>out: 63x63x64<br/>18,496 params"]
        L7["BatchNormalization<br/>out: 63x63x64<br/>256 params"]
        L8["Conv2D<br/>64 filters, 3x3, valid, relu<br/>out: 61x61x64<br/>36,928 params"]
        L9["BatchNormalization<br/>out: 61x61x64<br/>256 params"]
        L10["MaxPooling2D<br/>pool 2x2, stride 2<br/>out: 30x30x64<br/>0 params"]
        L11["Dropout<br/>rate = 0.25<br/>out: 30x30x64<br/>0 params"]
        L6 --> L7 --> L8 --> L9 --> L10 --> L11
    end

    subgraph B3["Block 3 — 128 filters"]
        direction TB
        L12["Conv2D<br/>128 filters, 3x3, same, relu<br/>out: 30x30x128<br/>73,856 params"]
        L13["BatchNormalization<br/>out: 30x30x128<br/>512 params"]
        L14["Conv2D<br/>128 filters, 3x3, valid, relu<br/>out: 28x28x128<br/>147,584 params"]
        L15["BatchNormalization<br/>out: 28x28x128<br/>512 params"]
        L16["MaxPooling2D<br/>pool 2x2, stride 2<br/>out: 14x14x128<br/>0 params"]
        L17["Dropout<br/>rate = 0.3<br/>out: 14x14x128<br/>0 params"]
        L12 --> L13 --> L14 --> L15 --> L16 --> L17
    end

    subgraph B4["Block 4 — 256 filters (single conv, not double like B1-B3)"]
        direction TB
        L18["Conv2D<br/>256 filters, 3x3, same, relu<br/>out: 14x14x256<br/>295,168 params"]
        L19["BatchNormalization<br/>out: 14x14x256<br/>1,024 params"]
        L20["MaxPooling2D<br/>pool 2x2, stride 2<br/>out: 7x7x256<br/>0 params"]
        L21["Dropout<br/>rate = 0.4<br/>out: 7x7x256<br/>0 params"]
        L18 --> L19 --> L20 --> L21
    end

    L22["GlobalAveragePooling2D<br/>out: 256<br/>0 params"]

    subgraph DH["Dense head"]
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
```

## Full per-layer table

| # | Layer | Type | Output shape | Kernel/Pool | Filters/Units | Dropout | Params |
|---|---|---|---|---|---|---|---|
| 0 | conv2d | Conv2D | 128x128x32 | 3x3, same | 32 | — | 896 |
| 1 | batch_normalization | BatchNormalization | 128x128x32 | — | — | — | 128 |
| 2 | conv2d_1 | Conv2D | 126x126x32 | 3x3, valid | 32 | — | 9,248 |
| 3 | batch_normalization_1 | BatchNormalization | 126x126x32 | — | — | — | 128 |
| 4 | max_pooling2d | MaxPooling2D | 63x63x32 | 2x2 | — | — | 0 |
| 5 | dropout | Dropout | 63x63x32 | — | — | 0.25 | 0 |
| 6 | conv2d_2 | Conv2D | 63x63x64 | 3x3, same | 64 | — | 18,496 |
| 7 | batch_normalization_2 | BatchNormalization | 63x63x64 | — | — | — | 256 |
| 8 | conv2d_3 | Conv2D | 61x61x64 | 3x3, valid | 64 | — | 36,928 |
| 9 | batch_normalization_3 | BatchNormalization | 61x61x64 | — | — | — | 256 |
| 10 | max_pooling2d_1 | MaxPooling2D | 30x30x64 | 2x2 | — | — | 0 |
| 11 | dropout_1 | Dropout | 30x30x64 | — | — | 0.25 | 0 |
| 12 | conv2d_4 | Conv2D | 30x30x128 | 3x3, same | 128 | — | 73,856 |
| 13 | batch_normalization_4 | BatchNormalization | 30x30x128 | — | — | — | 512 |
| 14 | conv2d_5 | Conv2D | 28x28x128 | 3x3, valid | 128 | — | 147,584 |
| 15 | batch_normalization_5 | BatchNormalization | 28x28x128 | — | — | — | 512 |
| 16 | max_pooling2d_2 | MaxPooling2D | 14x14x128 | 2x2 | — | — | 0 |
| 17 | dropout_2 | Dropout | 14x14x128 | — | — | 0.3 | 0 |
| 18 | conv2d_6 | Conv2D | 14x14x256 | 3x3, same | 256 | — | 295,168 |
| 19 | batch_normalization_6 | BatchNormalization | 14x14x256 | — | — | — | 1,024 |
| 20 | max_pooling2d_3 | MaxPooling2D | 7x7x256 | 2x2 | — | — | 0 |
| 21 | dropout_3 | Dropout | 7x7x256 | — | — | 0.4 | 0 |
| 22 | global_average_pooling2d | GlobalAveragePooling2D | 256 | — | — | — | 0 |
| 23 | dense | Dense | 512 | — | 512 units | — | 131,584 |
| 24 | batch_normalization_7 | BatchNormalization | 512 | — | — | — | 2,048 |
| 25 | dropout_4 | Dropout | 512 | — | — | 0.5 | 0 |
| 26 | dense_1 | Dense (softmax output) | 22 | — | 22 units | — | 11,286 |

**Total: 729,910** (verified match with `model.count_params()`)

All Conv2D layers use kernel_size (3,3), stride (1,1), activation relu.
All BatchNormalization layers use momentum=0.99, epsilon=0.001 (Keras
defaults). All MaxPooling2D layers use pool_size (2,2), stride (2,2).
