from src.modeling import evaluation, explain
from src.modeling.estimators import make_pipeline
from src.modeling.features.build_features import build_feature_table
from src.modeling.split import variant_groups


def test_scores_perfect_and_wrong():
    perfect = evaluation.scores([0, 1, 1, 0], [0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert perfect["accuracy"] == perfect["f1"] == perfect["roc_auc"] == 1.0
    wrong = evaluation.scores([0, 1], [1, 0], [0.9, 0.1])
    assert wrong["accuracy"] == 0.0 and wrong["roc_auc"] == 0.0


def test_cross_validation_with_groups(products, cfg):
    X, y = build_feature_table(products, cfg)
    model = make_pipeline("logistic_regression", X, cfg)
    cv = evaluation.cross_validate_model(model, X, y, folds=3, random_state=42,
                                         groups=variant_groups(products["review_id"]))
    assert cv["cv_f1_mean"] > 0.9
    assert {"cv_roc_auc_mean", "cv_roc_auc_std", "cv_accuracy_mean"} <= set(cv)


def test_explain_logistic_weights(products, cfg):
    X, y = build_feature_table(products, cfg)
    model = make_pipeline("logistic_regression", X, cfg).fit(X, y)
    labels = explain.text_labels(cfg)                       # as in the real pipeline
    weights = explain.feature_weights(model, labels).set_index("feature")["weight"]
    assert weights["word: excellent"] > 0                  # pushes towards high
    assert weights["word: bad"] < 0                        # pushes towards not high


def test_readable_feature_names():
    assert explain.readable("txt__waste money") == "word: waste money"
    assert explain.readable("cat__main_category_Electronics") == "category: Electronics"
    assert explain.readable("num__log_rating_count") == "log_rating_count"
    labels = {"review_title": "word", "review_content": "review word"}
    assert explain.readable("txt_review_title__great", labels) == "word: great"
    content = explain.readable("txt_review_content__works well", labels)
    assert content == "review word: works well"
