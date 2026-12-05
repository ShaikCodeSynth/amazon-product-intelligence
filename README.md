<p align="center">
  <a href="https://shaikcodesynth-amazon-product-intellige-appstreamlit-app-5xorxq.streamlit.app">
    <img src="docs/images/banner.png" alt="Amazon Product Intelligence - will this product be rated 4.2+ stars?" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://shaikcodesynth-amazon-product-intellige-appstreamlit-app-5xorxq.streamlit.app"><img src="https://img.shields.io/badge/Live%20demo-Open%20the%20app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live demo"></a>
  <a href="https://github.com/ShaikCodeSynth/amazon-product-intelligence/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/ShaikCodeSynth/amazon-product-intelligence/tests.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <img src="https://img.shields.io/badge/tests-157%20passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white" alt="157 tests passing">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/SQLite-prediction%20log-003B57?logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black" alt="ruff">
  <img src="https://img.shields.io/badge/license-MIT-F7C948" alt="MIT license">
</p>

<p align="center">
  <b>From a raw Amazon India product file to a tested, versioned and monitored web app<br>
  that predicts whether a product will be highly rated (4.2 stars or more).</b>
</p>

---

## ✨ Highlights

| Feature | What it gives you |
|---|---|
| 🎯 **Two models, two questions** | **Existing product** uses reviews (F1 **0.75**, ROC-AUC **0.85**). **New listing** needs no reviews at all (F1 **0.71**, ROC-AUC **0.81**). |
| 📏 **Honest scores** | Every score comes with a **95% bootstrap range**; the decision threshold is chosen from the **cost of mistakes**, not fixed at 0.5. |
| 🗂️ **Model registry** | Versioned models with **SHA-256** checks, a **release gate** that blocks worse models, **rollback** and an audit trail. |
| 📈 **Monitoring** | Every prediction is logged; **drift (PSI)** against the training data gives an OK / WATCH / ACT status with a playbook. |
| ✅ **Engineering** | 157 tests, ruff lint + format, pre-commit, and CI that cleans the data, trains both models and tests every app page. |
| 🌐 **Live** | Public Streamlit app with demo traffic - **[open it](https://shaikcodesynth-amazon-product-intellige-appstreamlit-app-5xorxq.streamlit.app)**. |

## 📸 The app

<table>
  <tr>
    <td width="50%"><img src="docs/images/app_home.png" alt="Home page: banner, key numbers and both live models"></td>
    <td width="50%"><img src="docs/images/app_predict.png" alt="Predict page: result card and the features that pushed the prediction"></td>
  </tr>
  <tr>
    <td align="center"><b>Home</b> - key numbers, both live models and their health</td>
    <td align="center"><b>Predict</b> - result, chance of 4.2★+ and what pushed it</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/app_monitoring.png" alt="Monitoring page: health status, volume and input drift"></td>
    <td width="50%">
      <b>Six pages</b><br><br>
      🏠 <b>Home</b> - both models side by side<br>
      ⭐ <b>Predict Product</b> - one product, explained<br>
      📄 <b>Batch Predict</b> - a CSV, with an audit trail<br>
      📊 <b>Model Info</b> - model card, ranges, charts<br>
      📈 <b>Monitoring</b> - volume and drift<br>
      🗂️ <b>Model Registry</b> - versions, gate, rollback
    </td>
  </tr>
  <tr>
    <td align="center"><b>Monitoring</b> - status, traffic and drift per input</td>
    <td></td>
  </tr>
</table>

## 🏗️ How it fits together

```mermaid
flowchart LR
    A[("📦 Raw data<br>amazon.csv<br>1,465 rows")]:::data --> B["🧹 Cleaning<br>9 steps · 18 rules"]:::step
    B --> C[("✨ Clean data<br>1,348 products")]:::data
    C --> D["📊 Analysis<br>13 tables · 9 charts"]:::step
    C --> E["🤖 Training<br>2 modes · 5-fold CV<br>threshold · ranges"]:::step
    E --> F{"🚦 Release gate"}:::gate
    F -- pass --> G[("🗂️ Registry<br>live version<br>+ SHA-256")]:::reg
    F -- fail --> R["❌ rejected<br>(live unchanged)"]:::bad
    G --> H["🌐 Streamlit app<br>6 pages"]:::app
    H --> I[("📝 Prediction log<br>SQLite")]:::data
    I --> J["📈 Drift check (PSI)<br>OK · WATCH · ACT"]:::mon
    J -. retrain .-> E

    classDef data fill:#FFF4E8,stroke:#FF9900,color:#232F3E
    classDef step fill:#FF9900,stroke:#E68A00,color:#FFFFFF
    classDef gate fill:#F59E0B,stroke:#B45309,color:#FFFFFF
    classDef reg fill:#00A8A8,stroke:#007C7C,color:#FFFFFF
    classDef app fill:#FF4F6D,stroke:#D93A56,color:#FFFFFF
    classDef mon fill:#232F3E,stroke:#111827,color:#FFFFFF
    classDef bad fill:#FDE2E4,stroke:#E5484D,color:#7F1D1D
```

## 📊 Results

Tested on **270 products the models never saw** (95% bootstrap range in brackets):

| Model | Accuracy | F1 | ROC-AUC | Cross-validated F1 | Threshold |
|---|:---:|:---:|:---:|:---:|:---:|
| Baseline (always "not high") | 0.537 | 0.000 | 0.500 | 0.000 | – |
| 🟢 **Existing product** - logistic regression | **0.785** | **0.746** (0.68–0.81) | **0.848** (0.80–0.89) | 0.699 ± 0.028 | 0.55 |
| 🔵 **New listing** - logistic regression | **0.733** | **0.710** (0.64–0.77) | **0.807** (0.76–0.86) | 0.663 ± 0.039 | 0.50 |

<p align="center">
  <img src="reports/modeling/reviewed/figures/03_feature_weights.png" width="49%" alt="Words and categories that push a prediction towards a high rating">
  <img src="reports/modeling/reviewed/figures/01_roc_curves.png" width="49%" alt="ROC curves of the models on the test set">
</p>

- 💬 **Words towards a high rating:** *excellent, awesome, charger* (titles), *looks* (review texts). **Towards not high:** *bad, okay, phone*, *ok*.
- 🏷️ **New listing** is driven by the category (*batteries & chargers* ↑, *headphones & earbuds* ↓) and description words (*mouse* ↑, *use* ↓).
- 🌲 Random forest was also tried in both modes and scored lower (cross-validated F1 0.663 and 0.639).

## 🤔 Key decisions

| Decision | Why |
|---|---|
| **Two models instead of one** | A product with reviews and a brand-new listing are different questions. One model trained on reviews would be useless for a new listing, so the `new_listing` model uses only what is known before the first review - and is honest that it is less accurate (F1 0.71 vs 0.75). |
| **Logistic regression over random forest** | It scored higher in 5-fold cross-validation in both modes (0.699 vs 0.663, 0.663 vs 0.639). It is also fast, and its weights show exactly which words and categories push a prediction - which the app shows to the user. |
| **Model chosen by cross-validation, not the test score** | One 270-product test set can be lucky. Cross-validation decides; the test set is used once, and every score is shown with a 95% bootstrap range. |
| **Threshold from the cost of mistakes, not 0.5** | The cut-off is the lowest-cost value on out-of-fold training predictions. The costs of a false alarm and a missed product are set in `config/modeling_config.yaml` (equal today), so a business that fears one mistake more can change them without touching code. |
| **Colour/size variants kept together in the split** | Variants of one product share the same reviews. Splitting them across train and test would leak the answer; grouping them keeps the test products truly unseen. |
| **A release gate before a model goes live** | Retraining must not quietly make things worse. A new version must beat the baseline by 0.05 F1 and stay within 0.01 cross-validated F1 of the live model, or it is rejected with the reason. |
| **Drift on inputs (PSI), not accuracy** | True ratings for new products arrive months later. Input drift is the earliest warning available, so it drives the OK / WATCH / ACT status. |

## 🚀 Quick start

```powershell
# 1. Get the code
git clone https://github.com/ShaikCodeSynth/amazon-product-intelligence.git
cd amazon-product-intelligence

# 2. Create the environment (once) - conda ...
conda env create -p ./ds_env -f environment.yml
conda activate ./ds_env
#    ... or pip:  python -m venv .venv,  activate it,
#                 pip install -r requirements.txt -r requirements-dev.txt

# 3. Start the app (the trained models are in the repo), then open http://localhost:8501
streamlit run app/streamlit_app.py

# 4. Optional: re-run the whole pipeline from the raw data
python -m src.cleaning.main            # clean
python -m src.analysis.main            # analyse
python -m src.modeling.main            # train + register both models (release gate decides)
python -m src.monitoring.replay        # simulated traffic for the Monitoring page
python -m pytest                       # 157 tests
```

## 🧭 The stages

| # | Stage | Command | Main output |
|---|---|---|---|
| 00 | ⚙️ Environment | `conda env create -p ./ds_env -f environment.yml` | `ds_env/` |
| 01 | 🔍 Understanding | `python src/understanding/01_load_data.py` … `08_outliers.py` | `logs/understanding.log` |
| 02 | 🧹 Cleaning | `python -m src.cleaning.main` | `data/processed/*.parquet` |
| 03 | 📊 Analysis | `python -m src.analysis.main` | `reports/analysis/` (13 tables, 9 charts) |
| 04 | 🤖 Machine learning | `python -m src.modeling.main` | `models/registry.json`, `reports/modeling/<mode>/` |
| 05 | 🌐 Deployment | `streamlit run app/streamlit_app.py` | Web app at http://localhost:8501 |
| 06 | 🛡️ Production | `python -m src.monitoring.replay` | `monitoring/predictions.db`, Monitoring + Registry pages |

<details>
<summary><b>🧹 02 · Data cleaning - 9 config-driven steps</b></summary>

<br>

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
</details>

<details>
<summary><b>📊 03 · Analysis - key findings</b></summary>

<br>

- Median price is **₹899**, and the median discount is **49%**. Cheap products get the deepest discounts (56% under ₹200, 33% at ₹5,000+).
- Ratings are high overall: **75%** of products have 4.0+ stars, and discount size barely affects rating.
- Three categories make up **97%** of products (Electronics, Home & Kitchen, Computers & Accessories).
- Popularity is concentrated: the top 10% of products hold **61%** of all ratings.
- Price and rating are not related (Spearman 0.08).

<p align="center">
  <img src="reports/analysis/figures/02_discount_by_price_band.png" width="49%" alt="Average discount by price band">
  <img src="reports/analysis/figures/04_products_per_category.png" width="49%" alt="Products per main category">
</p>
</details>

<details>
<summary><b>🤖 04 · Machine learning - modes, fair evaluation, threshold</b></summary>

<br>

- **Target:** `is_high_rated` = rating ≥ 4.2 (46% of products).
- **Two model modes** (`config/modeling_config.yaml` → `modes`):

  | Mode | Question it answers | Inputs |
  |---|---|---|
  | `reviewed` - Existing product | Will this product, with its reviews so far, be rated 4.2+? | prices, discount, rating count, review count, categories, words in review titles, review texts and description |
  | `new_listing` - New listing | Before any reviews: is this listing likely to be rated 4.2+? | prices, discount, categories, words in the description |

- **Fair evaluation:** 80/20 split with colour/size variants kept on the same side; feature steps fitted on training data only; model chosen by 5-fold cross-validation; test scores with **95% bootstrap ranges** (1,000 resamples).
- **Decision threshold:** the lowest-cost value on out-of-fold training predictions, using the costs in `config/modeling_config.yaml` → `decision`.
- Cross-validation is the steadier estimate; the test score of one split can be higher by luck, which the ranges show.
</details>

<details>
<summary><b>🛡️ 06 · Production operation - registry, gate, rollback, monitoring, CI</b></summary>

<br>

| Part | What it does | Where |
|---|---|---|
| **Model registry** | Every training run is saved as a new version (`reviewed-v2`, …) with its metadata and SHA-256. The app loads only the live version and refuses a file whose SHA-256 changed. | `src/modeling/registry.py`, `models/registry.json` |
| **Release gate** | A new version goes live only if its test F1 beats the baseline by at least 0.05, and its cross-validated F1 is no more than 0.01 below the live version. Otherwise it is kept as `rejected`, with the reason. | `config/modeling_config.yaml` → `registry` |
| **Rollback** | Go back to the previous retired version, with a reason, from the Model Registry page. Every action is kept in the audit trail. Switched off on the public demo. | Model Registry page |
| **Prediction log** | Every prediction (form, batch, replay) is saved with time, request ID, model version, threshold, latency and inputs. | `src/monitoring/prediction_log.py` |
| **Drift check** | Compares recent inputs and model scores with the training data using PSI: below 0.10 OK, 0.10+ WATCH, 0.25+ ACT. Needs at least 300 predictions. | `src/monitoring/drift.py` |
| **Health + playbook** | Each status comes with what to do next (keep going, investigate, retrain). | `src/monitoring/health.py` |
| **Traffic replay** | Sends held-out test products through the live model to fill the log for a demo. | `python -m src.monitoring.replay` |
| **Public demo** | On Streamlit Community Cloud the app turns rollback off and adds demo traffic by itself. | `config/deployment_config.yaml` → `public_demo` |
| **Lint + format** | ruff runs before every commit (pre-commit) and in CI. | `.pre-commit-config.yaml`, `pyproject.toml` |
| **CI** | For every push and pull request, GitHub lints the code, cleans the data, trains and registers both models, then runs all tests, including every app page. | `.github/workflows/tests.yml` |

**Retraining routine** - when a status is ACT, or new data arrives:
1. Run `python -m src.modeling.main`.
2. Read the gate decision in the log or on the Model Registry page.
3. If the new version is live and predictions look wrong, roll back on the Model Registry page with a reason.

```powershell
python -m src.modeling.main --mode new_listing          # retrain one mode (registered as the next version)
python -m src.modeling.predict --mode reviewed          # predict 5 products with the live model
python -m src.monitoring.replay --rows 600 --days 7     # simulated traffic for the Monitoring page
python -m src.monitoring.replay --clear                 # remove the simulated traffic again
pre-commit install                                      # run ruff before every commit (once per clone)
```
</details>

<details>
<summary><b>📁 Project structure</b></summary>

<br>

```
amazon-product-intelligence/
├── app/                    Streamlit web app (entry: streamlit_app.py, pages/, requirements.txt for the cloud)
├── config/                 YAML settings per stage (cleaning, analysis, modeling, deployment)
├── data/
│   ├── raw/                amazon.csv – original data, never edited
│   ├── processed/          clean products + reviews (Parquet, re-created by the pipeline)
│   ├── features/           feature table per model mode
│   ├── quarantine/         rejected rows with reasons
│   └── samples/            example CSV for the app
├── docs/images/            README banner and app screenshots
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
├── tests/                  157 automatic tests, one folder per stage
├── environment.yml         conda environment (defaults channel)
├── requirements.txt        pip alternative to environment.yml
├── requirements-dev.txt    ruff + pre-commit
├── pyproject.toml          project info, pytest and ruff settings
├── .pre-commit-config.yaml ruff before every commit
├── .github/workflows/      lint, train and test on GitHub for every push
└── LICENSE                 MIT (code only; the dataset keeps its own terms)
```
</details>

## 🧠 Design principles

- 🔒 **The raw data is never changed** - every change is a pipeline step, recorded in the logs.
- ⚙️ **Settings live in config files** (`config/*.yaml`), not in the code.
- 🚫 **No data leakage** - the rating is never a feature; every learned step is fitted on training data only.
- 📦 **What was tested is what ships** - the registered model is the exact model scored on the test set.
- ⚖️ **Comparisons are honest** - every model must beat a baseline, scores come with ranges, bar charts start at zero.
- 🔎 **Every prediction is traceable** to a model version, a threshold and a request ID.

## ⚠️ Limits

- Use **Existing product** only when reviews are available; for brand-new listings use **New listing** (F1 0.71 vs 0.75).
- About **1 in 4 to 5 predictions is wrong** - a screening aid, not a final decision.
- 1,348 products from amazon.in at one point in time; no sales numbers, so `rating_count` is the popularity measure.
- Drift is measured on inputs; true accuracy on new products is known only once they collect ratings.
- The monitoring data on the public demo is simulated, not real traffic.

<details>
<summary><b>🛠️ Troubleshooting</b></summary>

<br>

| Problem | Fix |
|---|---|
| `conda` is not recognized, or `conda env list` shows nothing | Use a normal PowerShell terminal, not "PowerShell Extension" |
| `ImportError: DLL load failed` … `An Application Control policy has blocked this file` | Windows Smart App Control blocks some conda-forge files; `environment.yml` uses the `defaults` channel. Recreate the env from it |
| NumPy crashes with `0xc06d007f` (Windows) | The MKL maths library fails on some PCs; `environment.yml` uses OpenBLAS (`nomkl`) |
| Browser shows `ERR_CONNECTION_REFUSED` | The app isn't running; start it and open http://localhost:8501 |
| `No live 'reviewed' model` in the app | Run `python -m src.modeling.main` |
| `... does not match its SHA-256 in the registry` | A model file was changed; retrain, or roll back to an intact version |
| Monitoring page says "No predictions logged yet" | Use the Predict pages, or run `python -m src.monitoring.replay` |
| `... not found - run the cleaning pipeline first` | Run the stages in order (Quick start, step 4) |
</details>

## 📚 Data source

- **Dataset:** [Amazon Sales Dataset](https://www.kaggle.com/datasets/karkavelrajaj/amazon-sales-dataset) by karkavelrajaj on Kaggle - product listings scraped from amazon.in (1,465 rows, 16 columns).
- **License:** the data stays under the terms set by its publisher on the Kaggle page. The MIT license in this repository covers the code only.
- **Personal data:** the file includes reviewer names and user IDs as published in the original dataset. The analysis only uses them as anonymous counts (for example, reviews per user).

---

<p align="center">
  Built by <a href="https://github.com/ShaikCodeSynth"><b>Shaik Basha</b></a> ·
  <a href="https://shaikcodesynth-amazon-product-intellige-appstreamlit-app-5xorxq.streamlit.app">Live demo</a> ·
  ⭐ Star the repo if you find it useful
</p>
