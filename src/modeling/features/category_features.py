"""Category features: one True/False column per category (one-hot encoding).

Categories with fewer than `min_count` training products are grouped
together as 'infrequent', and categories never seen in training are ignored,
so new products with a new category do not break the model.
"""

from sklearn.preprocessing import OneHotEncoder


def category_transformer(min_count: int) -> OneHotEncoder:
    return OneHotEncoder(min_frequency=min_count, handle_unknown="infrequent_if_exist",
                         sparse_output=True)
