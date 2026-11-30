# Amazon Sales Dataset – End-to-End Data Science Project

[![tests](https://github.com/ShaikCodeSynth/amazon_sales_data_science_project/actions/workflows/tests.yml/badge.svg)](https://github.com/ShaikCodeSynth/amazon_sales_data_science_project/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

From a raw Amazon India product file to a **web app that predicts whether a product will be highly rated** (4.2 stars or more).

The project covers every stage of a data science workflow: environment setup, data understanding, cleaning, analysis, machine learning and deployment. Each stage is a tested Python package with its own config file and log.

| | |
|---|---|
| **Data** | `amazon.csv` – 1,465 product listings from amazon.in (prices, discounts, ratings, reviews) |
| **Clean data** | 1,348 unique products + 10,588 reviews |
| **Model** | Logistic regression on price, discount, popularity, category and the words in review titles, review texts and product descriptions |
| **Model result** | 78% accuracy · F1 0.76 · ROC-AUC 0.85 on unseen products (baseline: 54% accuracy) |
| **App** | Local Streamlit app: predict one product, predict a CSV, view model info |
| **Tests** | 94 automatic tests (`python -m pytest`), run on GitHub for every push |

<p align="center">
  <img src="reports/modeling/figures/03_feature_weights.png" width="49%" alt="Words and categories that push a prediction towards a high rating">
  <img src="reports/modeling/figures/01_roc_curves.png" width="49%" alt="ROC curves of the models on the test set">
</p>

---

## Quick start

Run these in a terminal (on Windows: a normal **PowerShell** terminal):

```powershell
# 1. Get the code
git clone https://github.com/ShaikCodeSynth/amazon_sales_data_science_project.git
cd amazon_sales_data_science_project

# 2. Create the environment (once) - conda ...
conda env create -p ./ds_env -f environment.yml
conda activate ./ds_env
#    ... or pip:  python -m venv .venv,  activate it,  pip install -r requirements.txt

# 3. Run the whole pipeline
Get-ChildItem src\understanding\0*.py | ForEach-Object { python $_.FullName }   # understand
python -m src.cleaning.main                                                     # clean
python -m src.analysis.main                                                     # analyse
python -m src.modeling.main                                                     # train model
python -m src.deployment.sample_data                                            # sample CSV for the app

# 4. Start the app, then open http://localhost:8501
streamlit run app/streamlit_app.py
```

Stop the app with **Ctrl + C** in its terminal. Check everything still works with `python -m pytest`.

---

## The stages

| # | Stage | Command | Main output |
|---|---|---|---|
| 00 | Environment | `conda env create -p ./ds_env -f environment.yml` | `ds_env/` |
| 01 | Understanding | `python src/understanding/01_load_data.py` … `08_outliers.py` | `logs/understanding.log` |
| 02 | Cleaning | `python -m src.cleaning.main` | `data/processed/amazon_clean.parquet`, `amazon_reviews.parquet` |
| 03 | Analysis | `python -m src.analysis.main` | `reports/analysis/` (13 tables, 9 charts, summary) |
| 04 | Machine learning | `python -m src.modeling.main` | `models/high_rating_model.joblib`, `reports/modeling/` |
| 05 | Deployment | `streamlit run app/streamlit_app.py` | Web app at http://localhost:8501 |

Each stage has a step-by-step PDF guide (folders, commands, full code, log, results) in the parent folder `coding_smith/`:
`00_Amazon_Sales_Conda_Environment_Setup.pdf` · `01_..._Data_Understanding_Guide.pdf` · `02_..._Data_Cleaning_Guide.pdf` · `03_..._Data_Analysis_Guide.pdf` · `04_..._Data_Modeling_Guide.pdf` · `05_Amazon_Sales_Deployment_Guide.pdf`

### 01 – Data understanding
Eight scripts check the raw file without changing it: shape, column names, real data types, missing values, duplicates, statistics, unique values and outliers.

### 02 – Data cleaning
A config-driven pipeline (`config/cleaning_config.yaml`) with 9 steps:

| Step | What it does | Rows |
|---|---|---|
| Text cleaning | Trim spaces; placeholders such as `\|` become missing values | 1,465 |
| Type conversion | `₹1,099` → 1099, `64%` → 64, `1,79,691` → 179691 | 1,465 |
| Remove duplicates | One row per `product_id` (keeps the highest `rating_count`) | 1,351 |
| Missing values | Rows with a missing rating or rating count → quarantine | 1,348 |
| Category split | `main_category`, `sub_category`, `product_type` | 1,348 |
| Review text | Remove image links from reviews; count reviews | 1,348 |
| Outlier flags | `is_<column>_outlier` columns (rows are kept) | 1,348 |
| Validation | 18 quality rules; failing rows → quarantine | 1,348 |
| Reviews table | One row per review | 10,588 reviews |

Rejected rows are saved to `data/quarantine/` with the reason, not silently deleted.

### 03 – Analysis – key findings
- Median price is **₹899**, and the median discount is **49%**. Cheap products get the deepest discounts (56% under ₹200, 33% at ₹5,000+).
- Ratings are high overall: **75%** of products have 4.0+ stars, and discount size barely affects rating.
- Three categories make up **97%** of products (Electronics, Home & Kitchen, Computers & Accessories).
- Popularity is concentrated: the top 10% of products hold **61%** of all ratings.
- Price and rating are not related (Spearman 0.08).

<p align="center">
  <img src="reports/analysis/figures/02_discount_by_price_band.png" width="49%" alt="Average discount by price band">
  <img src="reports/analysis/figures/04_products_per_category.png" width="49%" alt="Products per main category">
</p>

### 04 – Machine learning
- **Target:** `is_high_rated` = rating ≥ 4.2 (46% of products).
- **Features:** log prices, discount, log rating count, number of reviews, categories, and TF-IDF words from review titles, full review texts and product descriptions.
- **Fair evaluation:**
  - 80/20 split, with colour and size variants that share reviews always kept on the same side.
  - Feature steps are fitted on training data only.
  - The model is chosen by 5-fold cross-validation.

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Baseline (always "not high") | 0.537 | 0.000 | 0.500 |
| **Logistic regression (chosen, C=2)** | **0.781** | **0.763** | **0.848** |
| Random forest | 0.748 | 0.699 | 0.823 |

- **Words towards high rating:** *excellent, awesome, charger* (titles), *looks* (review texts).
- **Words towards not high:** *bad, okay, phone* (titles), *ok* (review texts).
- **Model improvement:** adding review texts and product descriptions raised cross-validated ROC-AUC from 0.742 to 0.790 and F1 from 0.659 to 0.699. Cross-validation on the training data is the more reliable estimate of the gain; the test-set jump (accuracy 71.5% → 78.1%) is larger than that.

### 05 – Deployment
A Streamlit app with 4 pages:

- **Home:** what the app does, plus the model's scores.
- **Predict Product:** enter prices, number of ratings, category and review titles (review texts and a product description are optional), and get a prediction, its probability, a confidence label and the words that influenced it.
- **Batch Predict:** upload a CSV (or use `data/samples/sample_products.csv`), see the predictions and skipped rows with reasons, and download the results.
- **Model Info:** the model comparison, charts, the features used and the model's limits.

Input is checked before predicting, so impossible values get a clear message instead of a crash. The app runs on `localhost` only.

---

## Data source

- **Dataset:** [Amazon Sales Dataset](https://www.kaggle.com/datasets/karkavelrajaj/amazon-sales-dataset) by karkavelrajaj on Kaggle: product listings scraped from amazon.in (1,465 rows, 16 columns).
- **License:** the data stays under the terms set by its publisher on the Kaggle page. The MIT license in this repository covers the code only.
- **Personal data:** the file includes reviewer names and user IDs as published in the original dataset. The analysis only uses them as anonymous counts (for example, reviews per user).

---

## Project structure

```
amazon_sales_dataset/
├── app/                    Streamlit web app (entry: streamlit_app.py, pages/)
├── config/                 YAML settings per stage (cleaning, analysis, modeling, deployment)
├── data/
│   ├── raw/                amazon.csv – original data, never edited
│   ├── processed/          clean products + reviews (Parquet)
│   ├── features/           feature table used by the model
│   ├── quarantine/         rejected rows with reasons
│   ├── interim/            optional per-step results of the cleaning pipeline
│   └── samples/            example CSV for the app
├── ds_env/                 conda environment (created from environment.yml)
├── logs/                   one log per stage
├── models/                 trained model + metadata (scores, versions)
├── reports/                cleaning report, analysis tables/charts, model report
├── src/
│   ├── understanding/      stage 01 scripts
│   ├── cleaning/           stage 02 package
│   ├── analysis/           stage 03 package (+ shared chart style)
│   ├── modeling/           stage 04 package
│   └── deployment/         stage 05 logic behind the app
├── tests/                  94 automatic tests, one folder per stage
├── environment.yml         Python 3.12, pandas, pyarrow, pyyaml, pytest,
│                           matplotlib-base, scikit-learn, streamlit, OpenBLAS
├── requirements.txt        pip alternative to environment.yml
├── pyproject.toml          project info and pytest settings
├── .github/workflows/      runs the tests on GitHub for every push
└── LICENSE                 MIT (code only; the dataset keeps its own terms)
```

---

## Design principles

- **The raw data is never changed.** Every change is made by a pipeline step and recorded in the logs.
- **Settings live in config files** (`config/*.yaml`), not in the code.
- **Logs share one format** across all stages:
  ```
  2026-11-29 15:31:32 | INFO | Rows before         : 1,465
  ```
- **No data leakage:** the rating is never a model feature, and every learned step is fitted on training data only.
- **Comparisons are honest:**
  - Every model must beat a baseline.
  - Categories with fewer than 10 products are left out of averages.
  - Bar charts start at zero.
- **Everything is tested:** `python -m pytest` runs 94 tests across all stages.

---

## Limits

- The model learns from reviews, so it suits products that **already have reviews**, not brand-new listings.
- About **1 in 4 to 5 predictions is wrong**, so use the model as a screening aid, not a final decision.
- The data covers 1,348 products from amazon.in at one point in time. There are no sales numbers, so `rating_count` is used as the popularity measure.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `conda` is not recognized, or `conda env list` shows nothing | Use a normal PowerShell terminal, not "PowerShell Extension" |
| NumPy crashes with `0xc06d007f` (Windows) | The MKL maths library fails on some PCs; `environment.yml` already uses OpenBLAS |
| Browser shows `ERR_CONNECTION_REFUSED` | The app isn't running; start it and open http://localhost:8501 |
| `No trained model found` in the app | Run `python -m src.modeling.main` |
| `... not found - run the cleaning pipeline first` | Run the stages in order (Quick start, step 2) |
