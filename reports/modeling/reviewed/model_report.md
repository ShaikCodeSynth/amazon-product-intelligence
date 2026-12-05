# Amazon Sales Dataset - Model Report (Existing product (has reviews))

Generated 2026-12-05 10:29. Mode: `reviewed`.

## Goal

Predict if a product is **highly rated** (rating >= 4.2) from: discounted_price, actual_price, discount_percentage, rating_count, reviews_in_data, main_category, sub_category, review_title, review_content, about_product.

- Products: 1,348 | High: 625 (46.4%) | Not high: 723 (53.6%)
- Train / test: 1,078 / 270 products (test set never used for training)

## Results (test set)

| model | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc | cv_f1_mean |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.537 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 |
| Logistic regression | 0.781 | 0.766 | 0.760 | 0.763 | 0.848 | 0.699 |
| Random forest | 0.748 | 0.782 | 0.632 | 0.699 | 0.823 | 0.663 |

**Best model: Logistic regression** (highest cross-validated F1). On the test set it reaches F1 0.76 and ROC-AUC 0.85, versus F1 0.00 / ROC-AUC 0.50 for the baseline.

## Decision threshold and score ranges

Threshold **0.55** (lowest cost of mistakes on out-of-fold training predictions; cost of a false positive 1, of a false negative 1). Test scores at this threshold, with the range from 270 test products resampled 1,000 times:

| Score | Value | 95% range |
| --- | --- | --- |
| accuracy | 0.785 | 0.737 - 0.833 |
| precision | 0.825 | 0.752 - 0.896 |
| recall | 0.680 | 0.593 - 0.758 |
| f1 | 0.746 | 0.681 - 0.805 |
| roc_auc | 0.848 | 0.805 - 0.891 |
| balanced_accuracy | 0.778 | 0.733 - 0.826 |

## Release

- Version: **reviewed-v1** - status **live**
- Release gate: first version of this mode; F1 gain over baseline 0.746
- SHA-256: `aad9fada9a09b9320a9def579674ee1ef728801b04dab8a3e7f91b8a686ff281`

## What drives the prediction

- Towards high rating: category: General Purpose Batteries & Battery Chargers, word: excellent, review word: looks, word: charger, word: awesome
- Towards not high: category: Headphones, Earbuds & Accessories, word: phone, word: bad, review word: ok, word: okay

## Charts

![01_roc_curves](figures/01_roc_curves.png)

![02_confusion_matrix](figures/02_confusion_matrix.png)

![05_threshold_costs](figures/05_threshold_costs.png)

![03_feature_weights](figures/03_feature_weights.png)

## Limits

- Reviews are written by customers who already rated the product, so this model suits judging products that have reviews - use the new_listing model for brand-new listings.
- 1,348 products is a small dataset; scores can move a few points with a different split.
- Colour/size variants share reviews; they are kept on the same side of the train/test split (group split) so the test score is not inflated.