import pandas as pd

from src.modeling.features.build_features import build_feature_table
from src.modeling.split import split_data, variant_groups


def test_variant_groups_join_shared_reviews():
    ids = pd.Series(["R1,R2", "R3", "R2,R4", "R5", "R4"])
    groups = variant_groups(ids)
    assert groups[0] == groups[2] == groups[4]            # linked through R2 and R4
    assert groups.nunique() == 3


def test_group_split_keeps_variants_together(products, cfg):
    X, y = build_feature_table(products, cfg)
    groups = variant_groups(products["review_id"])
    data = split_data(X, y, cfg["split"], groups)
    train_groups = set(groups.loc[data.X_train.index])
    test_groups = set(groups.loc[data.X_test.index])
    assert not train_groups & test_groups
    assert len(data.X_train) + len(data.X_test) == len(X)


def test_plain_split_is_stratified(products, cfg):
    X, y = build_feature_table(products, cfg)
    data = split_data(X, y, cfg["split"])
    assert abs(data.y_train.mean() - data.y_test.mean()) < 0.1
    assert len(data.X_test) == 12                         # 20% of 60
