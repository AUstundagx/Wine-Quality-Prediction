# Kaggle Wine Reviews – Wine Quality and Price Prediction from Tasting Notes

> Applied Artificial Intelligence Course – Term Project
> Student: Ahmet Üstündağ (individual)

In this project, using approximately 130,000 wine tasting notes published by Wine Enthusiast (Kaggle *Wine Reviews*), a wine's **score (`points`, 80–100)**, **score class**, **country**, **grape variety**, and **log-price** were predicted from the taster's free-text review. Text was vectorized via TF-IDF, country / variety / taster / price information was added as meta-features, and Ridge, LinearSVR, LightGBM, MLP, Multinomial Naive Bayes, and LinearSVC models were compared. The best score prediction was achieved with LightGBM (TF-IDF 5k + meta) at **test R² = 0.772 (MAE = 1.15 points)**; on the same subset as Kim (2022), an R² of **0.746** was reached instead of 0.59 in the text + meta scenario.

---

## Table of Contents

1. [Project Objective]
2. [Dataset]
3. [Repository Structure]
4. [Setup and Execution]
5. [Notebook Workflow]
6. [Code Explanation by Library]
7. [Models and Code Explanations]
8. [Model Results]
9. [Literature Comparison]
10. [Discussion and Limitations]
11. [References]

---

## 1. Project Objective

When wine critics score a wine, they also write a 2–3 sentence tasting note. The core question of this project is: **How well can we predict a wine's score, country, grape variety, and price by looking solely at this text (and a small amount of metadata)?** These text-based predictions make it possible both to interpret the relationship between tasting language and score, and to compare classical machine learning methods with neural network-based studies.

Tasks solved in the notebook:

* **`points` regression** (scores between 80–100): Ridge, LinearSVR, LightGBM, MLP, and optionally sentence embeddings
* **`points_class` classification**: scores are divided into 4 groups (80–84, 85–89, 90–94, 95–100); this grouping was used instead of 21 individual scores to reduce class imbalance
* **`country` (43 classes) and `variety` (651 classes) classification**: Multinomial NB and LinearSVC
* **`log(price)` regression**: price prediction using only text and categorical information, intentionally excluding `points` and price data from the input
* **Literature comparison**: on the same subset as Kim (2022), and via country / variety classification with Robson & Amdahl-Culleton (2018)

## 2. Dataset

* **Source:** [https://www.kaggle.com/datasets/zynicide/wine-reviews](https://www.kaggle.com/datasets/zynicide/wine-reviews) (`winemag-data-130k-v2.csv`)
* **Raw dimensions:** 129,971 rows, 14 columns
* **After duplicate removal:** 119,955 rows (10,016 rows with identical `description` were removed)

| Feature | Description |
| --- | --- |
| `description` | Free-text tasting note (primary input) |
| `points` | Taster score (80–100) |
| `price` | Price (missing: ~6.9%) |
| `country`, `province`, `variety`, `taster_name` | Categorical metadata |

**EDA findings (notebook Section 2):**

* **Missing values:** Most missing values occur in `region_2` (61.1%), `designation` (28.8%), `taster_twitter_handle` (24.0%), `taster_name` (20.2%), and `region_1` (16.4%). `price` is missing in 6.9%; `country` and `province` are missing in only 63 rows (0.05%), and `variety` in 1 row. `description`, `points`, `title`, and `winery` are complete. Seven columns with excessive missing values or no contribution to the model (`Unnamed: 0`, `taster_twitter_handle`, `region_1`, `region_2`, `designation`, `winery`, `title`) were dropped; missing `taster_name` entries were labeled as `"Unknown"`; and a `price_missing` flag was added for missing prices.
* **Score distribution:** `points` ranges from 80 to 100, with a mean of 88.45, median of 88, and standard deviation of 3.04. The distribution concentrates between 85 and 91, with sparse tails.
* **Price distribution:** Strongly right-skewed (mean 35.36, median 25, min 4, max 3,300). Since `log10(price)` yields an approximately symmetric distribution, a `log1p` transformation was used for price prediction. The correlation between `points` and `log10(price)` is **0.612**; thus, price is a strong indicator of score.
* **Class imbalance:** The distribution of score groups (after deduplication) is 80–84: 12,085 (10.1%), 85–89: 62,291 (51.9%), 90–94: 43,188 (36.0%), 95–100: 2,391 (2.0%). `country` and `variety` are long-tailed: while the median size of country classes is 86, the largest class (US) has 54,504 rows; the median size of the 707 grape varieties is only 6 (largest is 13,272). This is clearly visible in the log-log plot (see 8.4).
* **Text length:** Tasting notes average 40.4 words (242.6 characters) in length; the shortest is 3 words and the longest is 135 words.
* **Duplicates:** No row is completely identical across all columns, but 10,016 rows share the exact same `description` text with another row. These rows were removed so that identical texts do not appear in both train and test sets and inflate results.

**Data splitting:** Train / Dev / Test = 70% / 10% / 20% (stratified by `points_class`, `random_state=42`) → **83,968 / 11,995 / 23,992** rows; the ratio of the four score groups is identical in every split (10.1% / 51.9% / 36.0% / 2.0%).

All statistics (median, TF-IDF vocabulary, OneHot, KMeans, scaler) are learned exclusively from the Train set.

## 3. Repository Structure

```
.
├── notebooks/
│   └── data_kaggle.ipynb
├── dataset/
│   ├── raw/Kaggle/winemag-data-130k-v2.csv     # excluded from git
│   └── data_processed/                         # wine_train/dev/test.csv
├── results/
│   ├── regression_results.csv
│   ├── classification_results.csv
│   ├── kim_subset_comparison.csv
│   ├── figures/
│   └── models/
├── requirements.txt
└── README.md

```

## 4. Setup and Execution

```bash
git clone https://github.com/AUstundagx/Wine-Quality-Prediction.git
cd Wine-Quality-Prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Download the dataset from Kaggle and place it under dataset/raw/Kaggle/
jupyter notebook notebooks/data_kaggle.ipynb

```

Settings at the top of the notebook:

| Variable | Default | Meaning |
| --- | --- | --- |
| `RANDOM_STATE` | 42 | Reproducibility |
| `QUICK` | `False` | If `True`, runs a quick trial on `QUICK_N` rows (results not included in report) |
| `RUN_EMBED` | `True` | If `True`, runs the sentence-transformers model (downloads model on first run, takes longer) |

**Runtime:** Durations measured in notebook outputs: LinearSVR takes 1–4 s per `C` value, LightGBM (`points`) ≈ 41 s, MLP (SVD + two `alpha` values) ≈ 70 s. Durations of other steps are not recorded in the notebook output; extracting MiniLM embeddings is a separate 656-batch encoding step for Train and also requires downloading the model on the first run.

## 5. Notebook Workflow

| Section | Content |
| --- | --- |
| 1 | Libraries and settings |
| 2 | Data loading and EDA |
| 3 | Preprocessing, target variables, Train/Dev/Test split |
| 4 | TF-IDF and meta-features |
| 5.1 | `points` regression models (Ridge, Ridge+meta, LinearSVR, LightGBM, MLP, optional embedding) |
| 5.2 | Classification (Multinomial NB, LinearSVC) |
| 5.3 | `log_price` regression (Ridge, LightGBM) |
| 6 | Comparison with Kim (2022) subset |
| 7 | Result tables, plots, literature table |
| 8 | Saving outputs |

---

## 6. Code Explanation by Library

> The "Where" column indicates the notebook section.

### 6.1 pandas

| Function / Structure | Where | Description |
| --- | --- | --- |
| `read_csv` | 2 | Loads the raw CSV file into a `DataFrame`. The file path is resolved by selecting the first existing path between the `WINE_DATA` environment variable or the default path under `../dataset/raw/Kaggle/`. Output: (129971, 14). |
| `DataFrame`, `dtypes`, `notna`, `isna`, `nunique` (summary table) | 2 | Aggregates data type, non-null / missing row count, missing percentage, and unique value count for each column into a single summary `DataFrame`; also serves as the source for the missing data plot. |
| `value_counts`, `describe` | 2 | `value_counts` provides frequencies of country / variety / score classes (most frequent countries, long-tail plot, statistics table similar to Robson & Amdahl-Culleton Table 2). `describe` gives mean, standard deviation, quartiles, and min / max values for `points`, `price`, and description length. |
| `duplicated`, `drop_duplicates`, `drop` | 2, 3 | `duplicated` counts duplicate rows (0 full-row duplicates, 10,016 identical `description`s). `drop_duplicates` removes rows containing identical review text (129,971 → 119,955). `drop` removes temporary text features and 7 uninformative columns. |
| `str.len`, `str.split`, `map` (text features, `clean_text`) | 2, 3 | `str.len` calculates character count, and `str.split(...).str.len()` calculates word count (`desc_word`, `n_words`). `map(clean_text)` applies the cleaning function to every review and produces the `desc_clean` column. |
| `fillna` | 3, 4 | Replaces missing `taster_name` values with `"Unknown"`; fills missing `log_price` values with the Train median to create `log_price_imputed`. Nulls in categorical columns are also filled with `"Unknown"` before passing to OneHot. |
| `cut` (`points` → `points_class`) | 3 | Bins scores between 80–100 into 4 ordered groups using `[79, 84, 89, 94, 100]` boundaries: 80–84, 85–89, 90–94, 95–100. |
| `groupby().agg()` | 2 | Computes mean score and review count per taster; tasters with more than 500 reviews are plotted (to illustrate that tasters differ in their scoring tendencies). |
| `to_csv` | 3, 8 | Saves Train / Dev / Test sets to `dataset/data_processed/` in Section 3, and saves regression, classification, and Kim comparison results to `results/` in Section 8. |

### 6.2 numpy

| Function | Where | Description |
| --- | --- | --- |
| `log1p`, `log10` | 2, 3 | `log1p(price)` = `log(1 + price)`; compresses the skewed price distribution to generate the target variable `log_price`. `log10` is used solely in EDA plots (price histogram, price–score hexbin, correlation) for the price axis. |
| `argsort` (KMeans cluster sorting, coefficient sorting) | 3, 7 | In Section 3, sorts KMeans cluster centers in ascending order of price to assign `price_class` labels from 0 (cheap) to 9 (expensive). In Section 7, sorts Ridge coefficients to identify the top 20 words increasing / decreasing the score the most. |
| `sqrt` (RMSE) | 4 | Used in the `rmse` function, which computes RMSE by taking the square root of `mean_squared_error`. |

### 6.3 re, os, time, warnings, joblib

| Function | Where | Description |
| --- | --- | --- |
| `re.sub` (`clean_text`) | 3 | Applies two regular expressions: replaces every character other than letters and spaces (digits, punctuation) with a space, then collapses consecutive spaces into one. Text is lowercased beforehand. |
| `os.makedirs`, `os.path.exists`, `os.environ` | 1, 2 | `makedirs` creates output directories (`data_processed`, `figures`, `models`) if they do not exist. `os.path.exists` picks the existing path among candidate data paths; `os.environ.get("WINE_DATA")` allows passing the data path via an environment variable. |
| `joblib.dump` | 8 | Saves TF-IDF, OneHotEncoder, StandardScaler, and the trained Ridge model in a single file (`ridge_meta.joblib`) so the model can be reused without retraining. |
| `time.time`, `warnings.filterwarnings` | 1, 5 | Measures model training duration; prevents warning messages from cluttering the output. |

### 6.4 matplotlib and seaborn

| Function | Where | Description |
| --- | --- | --- |
| `plt.subplots`, `savefig`, `hexbin`, `hist`, `barh` | 2, 7 | `subplots` creates figures and axes for side-by-side plots; `savefig` saves plots at 150 dpi under `results/figures/`. `hexbin` visualizes dense scatter points as density (price–score, true–predicted). `hist` plots price and residual distributions, while `barh` displays model R² values, coefficients, and feature importances as horizontal bars. |
| `sns.barplot`, `sns.countplot`, `sns.set_theme` | 1, 2 | `barplot` plots missing value ratios across columns, and `countplot` plots the frequency of each score value. `set_theme(style="whitegrid")` applies a unified visual style to all plots. |

### 6.5 scipy

| Function | Where | Description |
| --- | --- | --- |
| `hstack`, `csr_matrix` (sparse matrix concatenation) | 4 | The TF-IDF matrix (66,755 columns, mostly zeros) is kept sparse. `hstack` horizontally stacks TF-IDF, OneHot categorical, and numerical columns; `csr_matrix` converts scaled numerical variables into sparse format. This keeps the 67k-column dataset in memory without converting it to a dense matrix. |

### 6.6 scikit-learn

**Splitting / feature extraction / preprocessing**

| Class / Function | Where | Description |
| --- | --- | --- |
| `train_test_split` (stratify) | 3, 6 | Splits the data in two steps: first 70% Train / 30% temporary, then 2/3 of the temporary set as Test (20%) and 1/3 as Dev (10%). `stratify=points_class` preserves score group proportions across every split. The same split is repeated in Section 6 for the Kim subset. |
| `TfidfVectorizer` (params: `ngram_range`, `min_df`, `max_features`, `sublinear_tf`) | 4 | Converts reviews into TF-IDF vectors. `stop_words="english"` removes common English words; `ngram_range=(1,2)` captures unigrams and bigrams (e.g., "barrel sample"); `min_df=5` filters out terms appearing in fewer than 5 reviews; `sublinear_tf=True` applies `1+log(tf)` to term frequency to dampen the effect of heavily repeated words. Vocabulary is learned only from Train. With an upper bound of `max_features=100000`, 66,755 features were obtained in practice; a separate smaller vocabulary with `max_features=5000` was built for the tree model. |
| `OneHotEncoder` (`min_frequency`, `handle_unknown`) | 4 | Converts `country`, `variety`, and `taster_name` columns into 0/1 vectors. `min_frequency=20` groups categories occurring fewer than 20 times into a single "infrequent" bucket; `handle_unknown="infrequent_if_exist"` assigns unseen categories in Dev / Test to this bucket instead of raising an error. (`handle_unknown="ignore"` is used in Section 6.) |
| `StandardScaler` | 4, 5.1 | Scales `log_price_imputed`, `price_missing`, and `n_words` to zero mean and unit variance (scale differences matter for Ridge / LinearSVR). In Section 5.1, the SVD output fed into the MLP is also scaled. |
| `TruncatedSVD` | 5.1 | Reduces the sparse TF-IDF + meta matrix to 256 dimensions (LSA). Since MLP does not train efficiently on sparse, high-dimensional inputs, a compact dense representation is needed. |
| `KMeans` (`price_class`) | 3 | Partitions `log_price` values in Train into `k=10` clusters to create 10 price classes (`price_class`), following Robson & Amdahl-Culleton; Dev / Test are assigned using the same centroids. Clusters are ordered from cheapest to most expensive. This column was added and saved to the dataset, though not used as a target in the final models (price was predicted continuously as `log_price` via regression). |

**Models**

| Class | Where | Description |
| --- | --- | --- |
| `Ridge` | 5.1, 5.3, 6 | L2-regularized linear regression. Controls overfitting across thousands of correlated TF-IDF features via `alpha`. Used in `points`, `log_price`, and Kim comparison; `alpha` is selected based on Dev R². |
| `LinearSVR` | 5.1 | Linear support vector regression. With `epsilon=0` and squared epsilon-insensitive loss, tests a different loss function similar to Ridge; the target mean is subtracted (to avoid penalizing the intercept). |
| `MLPRegressor` | 5.1 | Two-hidden-layer `(256, 64)` neural network using SVD-reduced inputs. With `early_stopping=True`, stops training when validation loss on 10% of the training data does not improve for 8 iterations. |
| `MultinomialNB` | 5.2 | Probabilistic classifier based on word counts; very fast and applicable even to the 651-class `variety` task. `alpha` is the Laplace smoothing parameter. |
| `LinearSVC` | 5.2 | Linear support vector classifier (one-vs-rest). A strong baseline for text classification; regularization is tuned via `C`. |

**Metrics**

| Function | Where | Description |
| --- | --- | --- |
| `r2_score`, `mean_absolute_error`, `mean_squared_error` | 4, 5 | R² measures the proportion of variance explained, MAE gives mean absolute error (in points), and RMSE (square root of MSE) provides an error metric more sensitive to large errors. |
| `accuracy_score`, `f1_score` (weighted / macro) | 4, 5.2 | `accuracy` is the proportion of correct predictions. `weighted` F1 averages scores weighted by class size; `macro` F1 gives equal weight to every class, exposing poor performance on rare classes in imbalanced data. |
| `ConfusionMatrixDisplay` | 7 | Plots the row-normalized confusion matrix for `points_class` (showing the proportion of each true class predicted into each class). |

### 6.7 LightGBM

| Function / Class | Where | Description |
| --- | --- | --- |
| `LGBMRegressor` | 5.1, 5.3, 6 | Gradient boosted decision tree regressor. With `learning_rate=0.05`, `num_leaves=63`, `subsample=0.8`, `colsample_bytree=0.3`, and `reg_lambda=1`, learns non-linear interactions (e.g., price × country) across 5,229 features (5,000 TF-IDF + meta). Also used in Section 6 as a simple price-only baseline model. |
| `lgb.early_stopping` | 5.1, 5.3 | Stops training when Dev error does not improve for 100 consecutive iterations and retains the best iteration (959 trees for `points`, 655 for `log_price`). The upper limit is 3,000 trees. |
| `feature_importances_`, `booster_.save_model` | 7, 8 | `feature_importances_` returns how many times each feature is used for splitting in trees; the top 20 most important features are plotted. `booster_.save_model` saves the trained model as `lgbm_points.txt`. |

### 6.8 sentence-transformers (optional)

| Function | Where | Description |
| --- | --- | --- |
| `SentenceTransformer("all-MiniLM-L6-v2").encode` | 5.1 (Model 6) | Encodes each review into a 384-dimensional dense semantic vector using a small pre-trained language model. These vectors are concatenated with meta-features and fed to Ridge. Batch encoding is performed with `batch_size=128`. |

---

## 7. Models and Code Explanations

### 7.1 `points` Regression

| # | Model | Input | Hyperparameter Grid (selected on dev) | Loss / Objective Function |
| --- | --- | --- | --- | --- |
| 1 | Ridge | TF-IDF (66k) | `alpha ∈ {0.3, 1, 3, 10}` | L2-regularized least squares |
| 2 | Ridge | TF-IDF + meta | `alpha ∈ {0.3, 1, 3, 10}` | same |
| 3 | LinearSVR | TF-IDF + meta | `C ∈ {0.03, 0.1, 0.3}`, `epsilon=0` | squared epsilon-insensitive loss |
| 4 | LightGBM | TF-IDF (5k) + meta | `lr=0.05`, `num_leaves=63`, early stopping | L2 |
| 5 | MLP | SVD(256) + meta | `alpha ∈ {1e-3, 1e-2}`, layers `(256, 64)` | MSE |
| 6 (opt.) | Ridge | MiniLM embedding + meta | `alpha ∈ {0.1, 1, 10, 100}` | L2 |

In all models, hyperparameters are selected strictly based on R² on the **Dev** set; the **Test** set is reserved solely for final reporting. Models were tested first with text alone and then with metadata to isolate the contribution of each information source.

#### Model 1 – Ridge (TF-IDF)

```python
a1, ridge_text = tune_ridge(X_tr, X_dv, X_te, y_tr, y_dv, [0.3, 1, 3, 10])

```

This is the baseline model operating solely on the TF-IDF representation of the review text. `tune_ridge` trains the model on Train for each `alpha`, evaluates Dev R², and returns the best model. Best `alpha=1` (Dev R² 0.6826); smaller `alpha` led to overfitting, while larger `alpha` caused underfitting. A linear model was chosen because it is fast, stable, and has interpretable coefficients on 66k-dimensional sparse text data. Test R² = **0.687**, MAE = 1.37.

#### Model 2 – Ridge (TF-IDF + meta)

```python
a2, ridge_meta = tune_ridge(X2_tr, X2_dv, X2_te, y_tr, y_dv, [0.3, 1, 3, 10])

```

Country / variety / taster (OneHot) and scaled `log_price_imputed`, `price_missing`, and `n_words` were added to Model 1's input. The goal is to measure how much non-text metadata contributes. Best `alpha=3` (Dev R² 0.7661). Test R² rose to **0.764** (+0.078), and MAE dropped to 1.18. This model is also the source for the word coefficient interpretation in Section 7 and is the saved artifact (`ridge_meta.joblib`).

#### Model 3 – LinearSVR

```python
LinearSVR(C=C, epsilon=0.0, loss="squared_epsilon_insensitive", dual=True, max_iter=5000).fit(X2_tr, y_tr - mu)

```

A different linear model trained on the same input as Model 2. Setting `epsilon=0` with squared loss and centering the target around its training mean (`mu`) yields an objective function very close to Ridge, though solved via a different optimization method. `C=0.3` was selected (Dev R² 0.7649; performance improved as `C` increased). As expected, the result matches Ridge: Test R² **0.764**, MAE 1.18. Thus, two distinct linear methods hit the same ceiling on identical inputs; non-linear models are needed for further gains.

#### Model 4 – LightGBM

```python
lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.05, num_leaves=63, subsample=0.8,
                  colsample_bytree=0.3, reg_lambda=1.0, ...).fit(Xt_tr, y_tr, eval_set=[(Xt_dv, y_dv)],
                  callbacks=[lgb.early_stopping(100)])

```

A tree-based model capable of learning feature interactions that linear models cannot capture (e.g., the same price carrying different meaning across different countries). Because trees do not scale efficiently to 66k sparse columns, the TF-IDF vocabulary was reduced to 5,000 terms (5,229 total inputs). Early stopping triggered at 959 trees. This model achieved the **best overall result**: Dev R² 0.7732, Test R² **0.772**, MAE **1.15**, RMSE **1.48**.

#### Model 5 – MLP

```python
svd = TruncatedSVD(n_components=256).fit(X2_tr)   # + StandardScaler
MLPRegressor(hidden_layer_sizes=(256, 64), alpha=alpha, early_stopping=True, n_iter_no_change=8, max_iter=100)

```

Chosen to evaluate a neural network alternative. Since MLP does not operate efficiently on 67k-dimensional sparse inputs, features were first reduced to 256 dimensions via TruncatedSVD and scaled. Because this compression introduced information loss, the model lagged behind the linear models: Dev R² 0.7317, Test R² **0.727**, MAE 1.26. The difference between `alpha=1e-3` and `1e-2` was negligible.

#### Model 6 (optional) – Ridge (MiniLM embeddings + meta)

384-dimensional sentence vectors extracted via `all-MiniLM-L6-v2` were concatenated with meta-features and passed to Ridge (`alpha=1`). Test R² was **0.685**, virtually identical to TF-IDF Ridge (0.687). A general-purpose embedding model could not leverage wine-tasting-specific vocabulary (e.g., "tannins", "barrel sample") as discriminatively as TF-IDF; without fine-tuning the embeddings, no gain was achieved.

### 7.2 Classification

| Target | Models | Note |
| --- | --- | --- |
| `points_class` (4 classes) | Multinomial NB, LinearSVC |  |
| `country` (43 classes) | Multinomial NB, LinearSVC |  |
| `variety` (650+ classes) | Multinomial NB | LinearSVC was not run as it would be too slow |

All three targets were predicted solely from the TF-IDF representation of the text (without meta-features), as country and variety are themselves targets. A shared `run_cls` function compares each hyperparameter value by Dev accuracy, selects the best one, and records Test results. For Multinomial NB, `alpha ∈ {0.01, 0.1, 0.5, 1.0}` was tested, and for LinearSVC, `C ∈ {0.1, 0.3, 1.0}` (`{0.3, 1.0}` for country); smaller `alpha` values (i.e., light smoothing) performed better for NB.

* **Why two models?** Naive Bayes is very fast and serves as a strong baseline for multi-class problems, while LinearSVC typically achieves higher accuracy in text classification. The results confirmed this: LinearSVC outperformed NB by roughly 2.5 percentage points on `points_class` and `country`.
* **Accuracy vs. macro F1 gap:** `country` accuracy is 85.5% while macro F1 is only 0.33; `variety` accuracy is 49.4% while macro F1 is 0.06. While the models accurately predict major classes (US, France, Italy; Pinot Noir, Chardonnay…), they almost never predict classes with very few samples (the long-tail problem).
* **`points_class`:** In the confusion matrix, the 85–89 class is correctly identified 83% of the time and 90–94 is identified 74% of the time, whereas 80–84 is correctly classified only 32% of the time (mostly misclassified into 85–89), and the 95–100 class (the small 2% group) is never correctly predicted (96% of predictions shift to 90–94). Thus, the model confuses boundary and extreme classes.

### 7.3 `log_price` Regression

The target is `log1p(price)`, trained exclusively on rows with known prices. Input: TF-IDF text + OneHot (`country`, `variety`, `taster_name`). **To prevent data leakage, `points` and price information were intentionally excluded from the input**; the model predicts price solely from the tasting note, country, variety, and taster.

* **Ridge** (`alpha ∈ {1, 3, 10}`, best 3): Test R² **0.531**, MAE 0.330, RMSE 0.435.
* **LightGBM** (TF-IDF 5k + OneHot, 655 trees): Test R² **0.564**, MAE 0.318, RMSE 0.419.

LightGBM again performs better. Since an MAE of 0.318 in log units corresponds to an average prediction error of roughly 37% of the price (multiplicative error), having a lower R² than in score prediction is expected: price also depends on factors not directly described in tasting notes (brand, production volume, rarity).

---

## 8. Model Results

> Values are stored in `results/*.csv`.

### 8.1 `points` Regression (test set)

| Model | Parameters | Dev R² | Test R² | MAE | RMSE |
| --- | --- | --- | --- | --- | --- |
| Ridge (TF-IDF) | alpha=1 | 0.6826 | 0.6865 | 1.369 | 1.734 |
| Ridge (TF-IDF + meta) | alpha=3 | 0.7661 | 0.7644 | 1.182 | 1.503 |
| LinearSVR (TF-IDF + meta) | C=0.3 | 0.7649 | 0.7644 | 1.184 | 1.504 |
| **LightGBM (TF-IDF5k + meta)** | n_est=959, lr=0.05, leaves=63 | **0.7732** | **0.7721** | **1.154** | **1.479** |
| MLP (SVD256 + meta) | hidden=(256,64), alpha=0.001 | 0.7317 | 0.7265 | 1.263 | 1.620 |
| Ridge (MiniLM embedding + meta) *(optional)* | alpha=1 | 0.6871 | 0.6854 | 1.372 | 1.737 |

### 8.2 Classification (test set)

| Target | Model | Accuracy | F1 (weighted) | F1 (macro) |
| --- | --- | --- | --- | --- |
| points_class | Multinomial NB | 0.7057 | 0.6932 | 0.4879 |
| points_class | LinearSVC | **0.7305** | 0.7130 | 0.4907 |
| country | Multinomial NB | 0.8289 | 0.8180 | 0.2791 |
| country | LinearSVC | **0.8552** | 0.8465 | 0.3345 |
| variety | Multinomial NB | 0.4939 | 0.4569 | 0.0596 |

> Note: In `classification_results.csv`, the Naive Bayes rows appear twice (because the NB cell in the notebook was executed twice); the values are identical, so each is shown once in the table.

### 8.3 `log_price` Regression (test set)

| Model | Dev R² | Test R² | MAE | RMSE |
| --- | --- | --- | --- | --- |
| Ridge (TF-IDF + categorical) | 0.5258 | 0.5309 | 0.330 | 0.435 |
| LightGBM (TF-IDF5k + categorical) | 0.5539 | 0.5642 | 0.318 | 0.419 |

### 8.4 Plots

**Exploratory Data Analysis**


Scores exhibit a roughly bell-shaped distribution concentrated between 85 and 91. The price distribution on a `log10` scale is approximately symmetric; raw prices are heavily skewed, which is why the `log1p` transformation was applied.


The data is concentrated in a few countries such as the US, Italy, and France, and a few varieties such as Pinot Noir, Chardonnay, and Cabernet Sauvignon.


Class frequencies drop rapidly on a log-log scale: a few classes are very large, while most are very small. This explains why macro F1 is much lower than accuracy in `country` and `variety` classification.


Scores increase as price increases (correlation 0.612). The plot on the right shows that tasters have differing average scores, indicating that taster identity also carries signal regarding the score.

**Model Results**


All models in `points` regression are shown side-by-side in terms of test R²; dashed lines mark Kim (2022)'s results of 0.54 (text only) and 0.59 (all features). All models (including text-only Ridge and the MiniLM model) outperform both lines. Since the lines belong to Kim's subset, this serves only as an approximate benchmark.


True vs. predicted scores and error distribution for the best model (LightGBM). Predictions cluster around the diagonal but "shrink toward the center" at the extremes: wines scoring 80–82 are overpredicted, while wines scoring 95+ are underpredicted. The error distribution is symmetric around zero (mean −0.00, standard deviation 1.48).


Ridge coefficients reveal a meaningful lexicon. Terms increasing the score the most are words of praise such as *gorgeous, beautiful, barrel sample, delicious, complex, impressive, rich, superb, elegant*; terms decreasing it the most indicate flaws and deficiencies, such as *lacks, sour, simple, bitter, odd, watery, flat, dull, lacking*. The positive weights of terms like "barrel sample" and "sample" likely stem from their frequent occurrence in high-scoring wines submitted by producers for tasting.


The most frequently used features in LightGBM are `log_price_imputed` (price) and `n_words` (review length), followed by terms such as *wine, flavors, fruit, drink, finish*, `country_US`, and specific taster indicators. Price ranking first aligns with the price–score correlation, while review length ranking second suggests that longer tasting notes are more common for higher-scoring wines.


LinearSVC confusion matrix for `points_class`: the 85–89 and 90–94 classes are largely identified correctly; the 80–84 class is mostly predicted as 85–89, and the 95–100 class is predicted almost entirely as 90–94 (96%). The model "pulls" extreme classes toward the middle classes.

## 9. Literature Comparison

**Comparison with Kim (2022)** (subset used by Kim consisting of 12 countries, 26 varieties, 12 tasters, and rows with non-missing prices; 67,217 rows in our dataset vs. 73,708 in the paper):

| Scenario (Kim subset) | Our test R² | Kim (2022) R² |
| --- | --- | --- |
| Price only | 0.4044 | 0.41 |
| Text only | 0.6676 | 0.54 |
| Text + price + variety + taster + country | 0.7458 | 0.59 |

In the price-only scenario, the results are virtually identical (0.404 vs. 0.41), confirming that we constructed a comparable subset and evaluation setup. In scenarios involving text, however, our results are substantially higher than Kim's (+0.13 and +0.16). Possible reasons include: using TF-IDF with bigrams and sublinear scaling (`sublinear_tf`), employing a regularized linear model (Ridge) instead of tree-based models, and removing duplicate reviews (which likely accounts for the subset having 67,217 rows instead of 73,708). Notably, removing duplicate reviews also ensures our results are not artificially inflated. This comparison is approximate, as Kim's exact preprocessing and splitting details are unknown.

**Comparison with Robson & Amdahl-Culleton (2018)** (same dataset, 70/10/20 split; test accuracies from Tables 4–6 in the paper):

| Target | Robson & Amdahl-Culleton: Naive Bayes | Robson & Amdahl-Culleton: LSTM | This Study |
| --- | --- | --- | --- |
| Country (43 classes) | 0.807 | 0.817 (class-specific LSTM), 0.806 (combined LSTM) | NB: 0.829 · **LinearSVC: 0.855** |
| Variety (707 classes; 651 in our train) | 0.448 | 0.529 (class-specific), 0.513 (combined) | NB: 0.494 |
| Price (10 classes, KMeans) | 0.468 | 0.483 (class-specific), 0.529 (combined) | Not classified; `log_price` regression R² = 0.564 |
| Points (21 classes) | 0.185 | 0.270 (class-specific), 0.260 (combined) | 4 classes: NB 0.706 · LinearSVC 0.731 (21 classes not tested) |

* **Country: successful.** Both Naive Bayes (0.829 > 0.807) and LinearSVC (0.855 > 0.817) outperformed Robson & Amdahl-Culleton's best LSTM model. A simple, fast linear model can compete with neural networks on this task.
* **Variety: partially successful.** Naive Bayes outperformed their NB (0.494 > 0.448) but fell behind the class-specific LSTM (0.529). LinearSVC was not run due to the high number of classes.
* **Price: not directly comparable.** Instead of classification, we performed continuous regression for price; `price_class` was generated, but no model was trained on it.
* **Points: not directly comparable.** They performed 21-class classification (each score as a separate class), whereas we used 4-class (grouped) classification. Because a 4-class problem has a higher chance baseline, comparing 0.73 against 0.27 is not a fair comparison. Instead, regression (R² = 0.77, MAE = 1.15 points) provides a more meaningful metric.
* **General note:** Because we removed duplicate descriptions (leaving 119,955 rows), we trained on a dataset that is not strictly identical to theirs; furthermore, results are based on a single random split. These figures should be interpreted as approximate benchmarks.

## 10. Discussion and Limitations

**Best model.** The best model for `points` prediction was **LightGBM (TF-IDF 5k + meta)** (Test R² 0.772, MAE 1.15 points, RMSE 1.48). The margins are small: the difference between Ridge / LinearSVR (0.764) and LightGBM (0.772) is only 0.008 R². Thus, a simple and fast linear model achieves nearly identical performance on text + metadata for this dataset. On average, predictions deviate from the true score by roughly 1.2 points.

**Text vs. metadata contribution.**

* With text alone, Ridge achieves R² = 0.687; adding metadata (especially price, country, variety, and taster) increases it to 0.764, adding approximately +0.08 R².
* With price alone (on the Kim subset), R² = 0.40, compared to 0.67 with text alone. Text is far more informative than price, and combining both yields the best result (0.75).
* Price and review length top the LightGBM feature importance chart. Meanwhile, Ridge coefficients are driven by words of praise and criticism (*gorgeous, delicious* ↔ *lacks, sour, simple*), showing that the model captures the evaluative tone of the critic's language.
* MiniLM embeddings did not outperform TF-IDF (0.685), and MLP lagged behind linear models (0.727) due to information loss from SVD dimensionality reduction.

**Error analysis.**

* The `points_class` confusion matrix shows that the model pulls predictions toward the middle classes: 67% of the 80–84 class is predicted as 85–89, and 96% of the 95–100 class is predicted as 90–94. Extreme scores cannot be distinguished well both because they are rare and because the language used in tasting notes for "good" and "exceptional" wines overlaps considerably.
* Although `country` and `variety` achieve high/moderate accuracy, their macro F1 scores are very low (0.33 and 0.06); rare classes are barely learned at all.
* Price prediction (R² 0.56) is noticeably weaker than score prediction, with an average error of around 37% of the actual price.

**Limitations.**

* **Taster scale:** Scores come from critics at a single publication (Wine Enthusiast); each taster has a different scoring average (see EDA plot), and missing `taster_name` entries (20%) were handled as "Unknown". Results may not generalize to scores from other sources.
* **Class imbalance:** The 95–100 score class accounts for only 2% of the data, and `country` and `variety` exhibit heavy long tails. Techniques such as class weighting or resampling were not explored.
* **Price outliers:** Prices range from 4 to 3,300; although the `log1p` transformation dampens their impact, very expensive wines can still skew predictions. Missing prices were imputed with the median alongside a missingness indicator flag.
* **Vocabulary size:** TF-IDF used `min_df=5` and up to 100,000 terms (66,755 in practice); because the tree model operated on only 5,000 terms, some lexical information may have been lost. Text cleaning retained only letters, discarding numbers (e.g., "drink from 2016", vintage years).
* **Single split:** Results rely on a single random (`random_state=42`) Train / Dev / Test split without confidence intervals from cross-validation. Small R² differences (e.g., 0.764 vs. 0.772) should not be interpreted as definitive superiority.
* **Price as input:** Price was used as an input feature in `points` models; when price is unknown, performance is limited to text-only accuracy (Ridge R² 0.687).
* **Comparison caveat:** Literature comparisons (Section 9) are approximate due to differences in preprocessing and data cleaning.

## 11. References

* Kim, B. (2022). Predictions of wine ratings using natural language processing. *Issues in Information Systems, 23*(3), 64–68. [https://doi.org/10.48009/3_iis_2022_107](https://doi.org/10.48009/3_iis_2022_107)
* Robson, F., & Amdahl-Culleton, L. (2018). Classy classification: Classifying and generating expert wine review. Stanford University, CS224N course report. [https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1184/reports/6909240.pdf](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1184/reports/6909240.pdf)
