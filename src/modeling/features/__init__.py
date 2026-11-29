"""Feature engineering.

Two kinds of work happen here:
  1. Row-by-row changes that need no learning (log of prices, cleaned text).
     These are safe to do on the whole table -> build_features.build_feature_table()
  2. Changes that LEARN from data (scaling, category list, word list).
     These must be fitted on the training rows only, so they live inside the
     model pipeline -> build_features.make_preprocessor()
"""
