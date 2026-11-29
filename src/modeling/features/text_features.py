"""Text features from the review titles (TF-IDF).

TF-IDF gives each word a score: high when the word is frequent in this
product's titles but rare across all products. Words like 'excellent' or
'waste of money' become numeric features the model can use.
"""

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def clean_titles(series: pd.Series) -> pd.Series:
    """Lower-case; commas between titles become spaces; keep letters only."""
    text = series.fillna("").str.lower().str.replace(",", " ", regex=False)
    return text.map(lambda t: re.sub(r"[^a-z\s]", " ", t)).str.replace(r"\s+", " ", regex=True) \
               .str.strip()


def text_transformer(text_cfg: dict) -> TfidfVectorizer:
    return TfidfVectorizer(max_features=text_cfg["max_features"],
                           ngram_range=tuple(text_cfg["ngram_range"]),
                           min_df=text_cfg["min_df"],
                           stop_words=text_cfg.get("stop_words"),
                           sublinear_tf=True)
