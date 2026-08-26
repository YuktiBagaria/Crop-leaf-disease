# Class distribution and imbalance (REVIEWER_CHANGES.md item 5, Tier 1)

## Class counts

Per-class image counts for train/valid/test are in `class_distribution.csv`
(table) and `class_distribution_train.png` (bar chart, sorted by training
count). `class_distribution_all_splits.png` shows train/valid/test side by
side in the same class order, confirming the split is proportionally
consistent across all three, not just train.

## Imbalance ratio

| Split | Largest class | Smallest class | Ratio (largest/smallest) |
|---|---|---|---|
| train | Tomato___Tomato_Yellow_Leaf_Curl_Virus (9,066) | Apple___Cedar_apple_rust (465) | **19.50:1** |
| valid | Tomato___Tomato_Yellow_Leaf_Curl_Virus (1,208) | Apple___Cedar_apple_rust (62) | 19.48:1 |
| test  | Tomato___Tomato_Yellow_Leaf_Curl_Virus (1,127) | Apple___Cedar_apple_rust (58)  | 19.43:1 |

The ratio is consistent to within 0.1 across all three splits, confirming
the 80:10:10 split preserved the original class proportions rather than
introducing its own imbalance.

## Weighted vs. macro metrics (evidence the imbalance isn't badly hurting the model)

Measured on `checkpoints/best_model_epoch13_valacc0.9608.keras` against
`test/` (6,137 images, the same evaluation behind the paper's 96.11%
test-accuracy claim, measured at 96.15%):

| Metric | Weighted | Macro | Gap |
|---|---|---|---|
| Precision | 96.48% | 95.87% | 0.61 pts |
| Recall | 96.15% | 95.16% | 0.99 pts |
| F1 | 96.20% | 95.31% | 0.89 pts |

(Macro values computed directly from the already-measured per-class
precision/recall/F1 -- a simple unweighted mean across the 22 classes, not
a new evaluation run.)

Weighted metrics are dominated by the large classes (e.g. Tomato YLCV's
1,127 test images vs. Apple Cedar rust's 58), while macro metrics weight
every class equally regardless of size -- so if the ~19.5:1 imbalance were
seriously hurting minority-class performance, macro scores would fall well
below weighted scores. Instead the gap is under one point on all three
metrics, indicating the model classifies the smallest classes almost as
reliably as the largest ones rather than defaulting to majority-class bias.
The one real per-class weak spot in the confusion matrix -- Corn Cercospora
leaf spot's 0.745 precision -- is driven by a specific symptom confusion
with Corn Northern Leaf Blight (32 of the model's total misclassifications,
the single largest confusion pair), and Northern Leaf Blight is itself a
mid-sized class (1,746 train images), not a rare one -- so this weak spot
looks like a genuine visual-similarity issue rather than a class-size
artifact.
