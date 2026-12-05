# Amazon Sales Dataset - Model Report (New listing (before any review))

Generated 2026-12-05 10:29. Mode: `new_listing`.

## Goal

Predict if a product is **highly rated** (rating >= 4.2) from: discounted_price, actual_price, discount_percentage, main_category, sub_category, about_product.

- Products: 1,348 | High: 625 (46.4%) | Not high: 723 (53.6%)
- Train / test: 1,078 / 270 products (test set never used for training)

## Results (test set)

| model | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc | cv_f1_mean |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.537 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 |
| Logistic regression | 0.733 | 0.715 | 0.704 | 0.710 | 0.807 | 0.663 |
| Random forest | 0.707 | 0.689 | 0.672 | 0.680 | 0.756 | 0.639 |

**Best model: Logistic regression** (highest cross-validated F1). On the test set it reaches F1 0.71 and ROC-AUC 0.81, versus F1 0.00 / ROC-AUC 0.50 for the baseline.

## Decision threshold and score ranges

Threshold **0.50** (lowest cost of mistakes on out-of-fold training predictions; cost of a false positive 1, of a false negative 1). Test scores at this threshold, with the range from 270 test products resampled 1,000 times:

| Score | Value | 95% range |
| --- | --- | --- |
| accuracy | 0.733 | 0.678 - 0.785 |
| precision | 0.715 | 0.634 - 0.795 |
| recall | 0.704 | 0.622 - 0.779 |
| f1 | 0.710 | 0.640 - 0.772 |
| roc_auc | 0.807 | 0.757 - 0.856 |
| balanced_accuracy | 0.731 | 0.677 - 0.785 |

## Release

- Version: **new_listing-v1** - status **live**
- Release gate: first version of this mode; F1 gain over baseline 0.710
- SHA-256: `3e084e57c705b870852bae41fb37746a7732131b02f046cdce760ffcd2f24603`

## What drives the prediction

- Towards high rating: category: General Purpose Batteries & Battery Chargers, description word: mouse, category: External Devices & Data Storage, description word: years, category: Accessories
- Towards not high: category: Headphones, Earbuds & Accessories, category: Printers, Inks & Accessories, description word: use, description word: remote, description word: mobile

## Charts

![01_roc_curves](figures/01_roc_curves.png)

![02_confusion_matrix](figures/02_confusion_matrix.png)

![05_threshold_costs](figures/05_threshold_costs.png)

![03_feature_weights](figures/03_feature_weights.png)

## Limits

- Uses only what is known before the first review (price, discount, category, description), so it is weaker than the reviewed model but valid for new listings.
- 1,348 products is a small dataset; scores can move a few points with a different split.
- Colour/size variants share reviews; they are kept on the same side of the train/test split (group split) so the test score is not inflated.