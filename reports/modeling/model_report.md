# Amazon Sales Dataset - Model Report

Generated 2026-11-29 17:47.

## Goal

Predict if a product is **highly rated** (rating >= 4.2) from its price, discount, popularity, category, review titles, review texts and product description.

- Products: 1,348 | High: 625 (46.4%) | Not high: 723 (53.6%)
- Train / test: 1,078 / 270 products (test set never used for training)

## Results (test set)

| model | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc | cv_f1_mean |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.537 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 |
| Logistic regression | 0.781 | 0.766 | 0.760 | 0.763 | 0.848 | 0.699 |
| Random forest | 0.748 | 0.782 | 0.632 | 0.699 | 0.823 | 0.663 |

**Best model: Logistic regression** (highest cross-validated F1). On the test set it reaches F1 0.76 and ROC-AUC 0.85, versus F1 0.00 / ROC-AUC 0.50 for the baseline.

## What drives the prediction

- Towards high rating: category: General Purpose Batteries & Battery Chargers, word: excellent, review word: looks, word: charger, word: awesome
- Towards not high: category: Headphones, Earbuds & Accessories, word: phone, word: bad, review word: ok, word: okay

## Charts

![01_roc_curves](figures/01_roc_curves.png)

![02_confusion_matrix](figures/02_confusion_matrix.png)

![03_feature_weights](figures/03_feature_weights.png)

## Limits

- Reviews are written by customers who already rated the product, so the model suits judging products that have reviews - not brand-new listings.
- 1,348 products is a small dataset; scores can move a few points with a different split.
- Colour/size variants share reviews; they are kept on the same side of the train/test split (group split) so the test score is not inflated.