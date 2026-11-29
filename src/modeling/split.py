"""Train / test split.

The test set is put aside once and only used for the final score, so the
model is judged on products it has never seen.

Variants (colour, size) of one product are separate rows but share reviews.
If one variant were in train and another in test, the model would have
'seen' the test product already and the score would look too good.
So products that share any review are grouped and always kept together.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series | None = None


def variant_groups(review_ids: pd.Series, separator: str = ",") -> pd.Series:
    """Group number per product; products sharing any review_id share a group."""
    parent = list(range(len(review_ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: dict[str, int] = {}
    for row, ids in enumerate(review_ids.fillna("")):
        for rid in filter(None, (r.strip() for r in ids.split(separator))):
            if rid in first_seen:
                a, b = find(row), find(first_seen[rid])
                if a != b:
                    parent[a] = b
            else:
                first_seen[rid] = row
    roots = [find(i) for i in range(len(review_ids))]
    codes = {root: n for n, root in enumerate(dict.fromkeys(roots))}
    return pd.Series([codes[r] for r in roots], index=review_ids.index, name="group")


def split_data(X: pd.DataFrame, y: pd.Series, split_cfg: dict,
               groups: pd.Series | None = None) -> Split:
    if groups is not None:
        n_splits = max(2, round(1 / split_cfg["test_size"]))      # 0.2 -> 5 folds, use one
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                  random_state=split_cfg["random_state"])
        train_idx, test_idx = next(cv.split(X, y, groups))
        return Split(X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx],
                     groups.iloc[train_idx])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=split_cfg["test_size"], random_state=split_cfg["random_state"],
        stratify=y if split_cfg.get("stratify", True) else None)
    return Split(X_train, X_test, y_train, y_test)
