# Amazon Product Intelligence – End-to-End Data Science Project

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://shaikcodesynth-amazon-product-intellige-appstreamlit-app-5xorxq.streamlit.app)
[![tests](https://github.com/ShaikCodeSynth/amazon-product-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/ShaikCodeSynth/amazon-product-intelligence/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Lint: ruff](https://img.shields.io/badge/lint-ruff-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

From a raw Amazon India product file to a **monitored web app that predicts whether a product will be highly rated** (4.2 stars or more).

**Live demo:** [shaikcodesynth-amazon-product-intellige-appstreamlit-app-5xorxq.streamlit.app](https://shaikcodesynth-amazon-product-intellige-appstreamlit-app-5xorxq.streamlit.app) - the public demo shows simulated monitoring traffic, and rollback is switched off there.

The project covers every stage of a data science workflow: environment setup, data understanding, cleaning, analysis, machine learning, deployment and **production operation** (model registry, release gate, rollback, monitoring). Each stage is a tested Python package with its own config file and log.

| | |
|---|---|
| **Data** | `amazon.csv` – 1,465 product listings from amazon.in (prices, discounts, ratings, reviews) |
| **Clean data** | 1,348 unique products + 10,588 reviews |
| **Models** | Two logistic-regression models: **Existing product** (uses reviews) and **New listing** (no reviews needed) |
| **Results** (unseen products, 95% range) | Existing product: F1 **0.75** (0.68–0.81), ROC-AUC **0.85** (0.80–0.89) · New listing: F1 **0.71** (0.64–0.77), ROC-AUC **0.81** (0.76–0.86) · Baseline F1 0.00 |
| **App** | Streamlit app ([live demo](https://shaikcodesynth-amazon-product-intellige-appstreamlit-app-5xorxq.streamlit.app)): predict, batch predict, model info, monitoring, model registry |
| **Operations** | Versioned registry with SHA-256 checks, release gate, rollback, prediction log, drift (PSI) |
| **Quality** | 147 automatic tests + ruff, run on GitHub for every push and pull request |

<p align="center">
  <img src="reports/modeling/reviewed/figures/03_feature_weights.png" width="49%" alt="Words and categories that push a prediction towards a high rating">
  <img src="reports/modeling/reviewed/figures/01_roc_curves.png" width="49%" alt="ROC curves of the models on the test set">
</p>

---

## Quick start

Run these in a terminal (on Windows: a normal **PowerShell** terminal):

```powershell
# 1. Get the code
git clone https://github.com/ShaikCodeSynth/amazon-product-intelligence.git
cd amazon-product-intelligence

# 2. Create the environment (once) - conda ...
conda env create -p ./ds_env -f environment.yml
conda activate ./ds_env
#    ... or pip:  python -m venv .venv,  activate it,
#                 pip install -r requirements.txt -r requirements-dev.txt

# 3. Run the whole pipeline
Get-ChildItem src\understanding\0*.py | ForEach-Object { python $_.FullName }   # understand
python -m src.cleaning.main                                                     # clean
python -m src.analysis.main                                                     # analyse
python -m src.modeling.main                                                     # train + register both models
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
| 04 | Machine learning | `python -m src.modeling.main` | `models/registry.json`, `models/<mode>-vN.joblib`, `reports/modeling/<mode>/` |
| 05 | Deployment | `streamlit run app/streamlit_app.py` | Web app at http://localhost:8501 |
| 06 | Production | `python -m src.monitoring.replay` | `monitoring/predictions.db`, Monitoring + Model Registry pages |

Each stage has a step-by-step PDF guide (folders, commands, full code, log, results) in the parent folder `coding_smith/`:
`00_Amazon_Sales_Conda_Environment_Setup.pdf` · `01_..._Data_Understanding_Guide.pdf` · `02_..._Data_Cleaning_Guide.pdf` · `03_..._Data_Analysis_Guide.pdf` · `04_..._Data_Modeling_Guide.pdf` · `05_Amazon_Sales_Deployment_Guide.pdf` · `06_Amazon_Sales_Production_Guide.pdf`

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
- **Two model modes** (`config/modeling_config.yaml` → `modes`):

  | Mode | Question it answers | Inputs |
  |---|---|---|
  | `reviewed` – Existing product | Will this product, with its reviews so far, be rated 4.2+? | prices, discount, rating count, review count, categories, words in review titles, review texts and description |
  | `new_listing` – New listing | Before any reviews: is this listing likely to be rated 4.2+? | prices, discount, categories, words in the description |

- **Fair evaluation:**
  - 80/20 split, with colour and size variants that share reviews always kept on the same side.
  - Feature steps are fitted on training data only.
  - The model is chosen by 5-fold cross-validation.
  - Test scores come with **95% bootstrap ranges** (1,000 resamples), because 270 test products make one number uncertain.
- **Decision threshold** is not fixed at 0.5: it is the lowest-cost value on out-of-fold training predictions, using the costs in `config/modeling_config.yaml` → `decision`.

| Model (test set) | Accuracy | F1 | ROC-AUC | Cross-validated F1 | Threshold |
|---|---|---|---|---|---|
| Baseline (always "not high") | 0.537 | 0.000 | 0.500 | 0.000 | – |
| **Existing product** – logistic regression | **0.785** | **0.746** (0.68–0.81) | **0.848** (0.80–0.89) | 0.699 ± 0.028 | 0.55 |
| **New listing** – logistic regression | **0.733** | **0.710** (0.64–0.77) | **0.807** (0.76–0.86) | 0.663 ± 0.039 | 0.50 |

- Random forest was also tried in both modes and scored lower (cross-validated F1 0.663 and 0.639).
- **Words towards high rating:** *excellent, awesome, charger* (titles), *looks* (review texts).
- **Words towards not high:** *bad, okay, phone* (titles), *ok* (review texts).
- **New listing** is driven by the category (*batteries & chargers* towards high, *headphones & earbuds* towards not high) and description words (*mouse* towards high, *use* towards not high).
- Cross-validation on the training data is the steadier estimate; the test score of one split can be higher by luck, which the ranges show.

### 05 – Deployment
A Streamlit app with 6 pages. A sidebar switch picks the model mode on every page.

- **Home:** both live models side by side: version, scores with ranges, threshold and health.
- **Predict Product:** the form shows only the inputs the chosen model uses. You get a prediction, its probability, a confidence label and a table of the features that pushed the prediction.
- **Batch Predict:** upload a CSV (or use `data/samples/sample_products.csv`). See predictions and skipped rows with reasons. Download results with the model version, threshold and request ID on every row.
- **Model Info:** model card with score ranges, cross-validation, the threshold chart, the comparison table, inputs and limits.
- **Monitoring:** predictions per day and input drift against the training data.
- **Model Registry:** all versions, release-gate decisions, file integrity, rollback and the audit trail.

Input is checked before predicting, so impossible values get a clear message instead of a crash. The app runs on `localhost` only.

### 06 – Production operation

How the models are run and maintained after training:

| Part | What it does | Where |
|---|---|---|
| **Model registry** | Every training run is saved as a new version (`reviewed-v2`, …) with its metadata and SHA-256. The app loads only the live version and refuses a file whose SHA-256 changed. | `src/modeling/registry.py`, `models/registry.json` |
| **Release gate** | A new version goes live only if its test F1 beats the baseline by at least 0.05, and its cross-validated F1 is no more than 0.01 below the live version. Otherwise it is kept as `rejected`, with the reason. | `config/modeling_config.yaml` → `registry` |
| **Rollback** | Go back to the previous retired version, with a reason, from the Model Registry page. Every action is kept in the audit trail. | Model Registry page |
| **Prediction log** | Every prediction (form, batch, replay) is saved with time, request ID, model version, threshold, latency and inputs. | `src/monitoring/prediction_log.py`, `monitoring/predictions.db` |
| **Drift check** | Compares recent inputs and model scores with the training data using PSI. Below 0.10 is OK, 0.10 or more is WATCH, 0.25 or more is ACT. It needs at least 300 predictions. | `src/monitoring/drift.py`, `config/deployment_config.yaml` → `monitoring` |
| **Health + playbook** | Each status comes with what to do next (keep going, investigate, retrain). | `src/monitoring/health.py` |
| **Traffic replay** | Sends held-out test products through the live model to fill the log for a demo. | `python -m src.monitoring.replay --rows 600 --days 7` |
| **Lint + format** | ruff runs before every commit (pre-commit) and in CI. | `.pre-commit-config.yaml`, `pyproject.toml` |
| **CI** | For every push and pull request, GitHub lints the code, cleans the data, trains and registers both models, then runs all 147 tests, including the app pages. | `.github/workflows/tests.yml` |

Useful commands:

```powershell
python -m src.modeling.main --mode new_listing          # retrain one mode (registered as the next version)
python -m src.modeling.predict --mode reviewed          # predict 5 products with the live model
python -m src.monitoring.replay --rows 600 --days 7     # simulated traffic for the Monitoring page
python -m src.monitoring.replay --clear                 # remove the simulated traffic again
pre-commit install                                      # run ruff before every commit (once per clone)
ruff check src app tests; ruff format src app tests     # lint and format by hand
```

**Retraining routine.** When a status is ACT, or new data arrives:
1. Run `python -m src.modeling.main`.
2. Read the gate decision in the log or on the Model Registry page.
3. If the new version is live and predictions look wrong, roll back on the Model Registry page with a reason.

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
│   ├── features/           feature table per model mode
│   ├── quarantine/         rejected rows with reasons
│   ├── interim/            optional per-step results of the cleaning pipeline
│   └── samples/            example CSV for the app
├── ds_env/                 conda environment (created from environment.yml)
├── logs/                   one log per stage
├── models/                 registry.json + versioned models and reference profiles
├── monitoring/             predictions.db – the prediction log (not in Git)
├── reports/                cleaning report, analysis tables/charts, model report per mode
├── src/
│   ├── understanding/      stage 01 scripts
│   ├── cleaning/           stage 02 package
│   ├── analysis/           stage 03 package (+ shared chart style)
│   ├── modeling/           stage 04 package (+ registry, threshold, uncertainty)
│   ├── deployment/         stage 05 logic behind the app
│   └── monitoring/         stage 06: prediction log, drift, health, replay
├── tests/                  147 automatic tests, one folder per stage
├── environment.yml         conda environment (defaults channel)
├── requirements.txt        pip alternative to environment.yml
├── requirements-dev.txt    ruff + pre-commit
├── pyproject.toml          project info, pytest and ruff settings
├── .pre-commit-config.yaml ruff before every commit
├── .github/workflows/      lint, train and test on GitHub for every push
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
- **What was tested is what ships:** the registered model is the exact model scored on the test set.
- **Comparisons are honest:**
  - Every model must beat a baseline.
  - Scores are shown with ranges.
  - Categories with fewer than 10 products are left out of averages.
  - Bar charts start at zero.
- **Every prediction is traceable** to a model version, a threshold and a request ID.
- **Everything is tested:** `python -m pytest` runs 147 tests across all stages.

---

## Limits

- Use **Existing product** only when reviews are available. For brand-new listings use **New listing**, which is less accurate (F1 0.71 vs 0.75).
- About **1 in 4 to 5 predictions is wrong**, so use the model as a screening aid, not a final decision.
- The data covers 1,348 products from amazon.in at one point in time. There are no sales numbers, so `rating_count` is used as the popularity measure.
- Drift is measured on inputs only; true accuracy on new products is known only once they collect ratings.
- The monitoring data shown after `replay` is simulated, not real traffic.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `conda` is not recognized, or `conda env list` shows nothing | Use a normal PowerShell terminal, not "PowerShell Extension" |
| `ImportError: DLL load failed` … `An Application Control policy has blocked this file` | Windows Smart App Control blocks some conda-forge files; `environment.yml` uses the `defaults` channel. Recreate the env from it |
| NumPy crashes with `0xc06d007f` (Windows) | The MKL maths library fails on some PCs; `environment.yml` uses OpenBLAS (`nomkl`) |
| Browser shows `ERR_CONNECTION_REFUSED` | The app isn't running; start it and open http://localhost:8501 |
| `No live 'reviewed' model` in the app | Run `python -m src.modeling.main` |
| `... does not match its SHA-256 in the registry` | A model file was changed; retrain, or roll back to an intact version |
| Monitoring page says "No predictions logged yet" | Use the Predict pages, or run `python -m src.monitoring.replay` |
| `... not found - run the cleaning pipeline first` | Run the stages in order (Quick start, step 3) |
