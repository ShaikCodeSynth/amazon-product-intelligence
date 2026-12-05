import pandas as pd

from src.cleaning.steps import review_text


def test_remove_urls_keeps_text_and_tidies_commas():
    s = pd.Series(
        ["good,https://m.media-amazon.com/x/81---F1.jpg,nice", "https://a.com/1.jpg", "no links here"]
    )
    result = review_text.remove_urls(s)
    assert result.iloc[0] == "good,nice"
    assert pd.isna(result.iloc[1])  # only a link -> empty -> missing
    assert result.iloc[2] == "no links here"


def test_count_items():
    s = pd.Series(["R1,R2,R3", "R1", None])
    assert review_text.count_items(s).tolist() == [3, 1, 0]


def test_run_adds_review_count_column():
    df = pd.DataFrame(
        {
            "review_id": ["R1,R2", "R3"],
            "review_title": ["Good,Bad", "Ok"],
            "review_content": ["fine,https://x.com/a.jpg", "great"],
        }
    )
    cfg = {
        "review_text": {
            "columns": ["review_title", "review_content"],
            "remove_urls": True,
            "count_from": "review_id",
            "count_column": "reviews_in_data",
        }
    }
    out = review_text.run(df, cfg).df
    assert out["reviews_in_data"].tolist() == [2, 1]
    assert out["review_content"].iloc[0] == "fine"
