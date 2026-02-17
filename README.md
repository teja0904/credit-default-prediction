# Credit Default Prediction

Predicting whether a borrower will experience financial distress within 2 years, using the [Give Me Some Credit](https://www.kaggle.com/datasets/brycecf/give-me-some-credit-dataset) dataset (150k borrowers, ~6.7% default rate). The dataset has only 10 raw features per borrower — the core of this project is engineering 115 meaningful features from those 10 and properly evaluating models under class imbalance.

**Stack:** Python, LightGBM, XGBoost, Scikit-Learn (Logistic Regression), Optuna (Hyperparameter Tuning), SHAP (Explainability)

---

## Results

5-fold stratified CV, with LightGBM and XGBoost tuned using 40 Optuna trials each (TPE sampler, 3-fold inner loop).

| Model | AUC | Avg Precision | Brier Score | Log Loss |
| :--- | :--- | :--- | :--- | :--- |
| XGBoost | 0.8659 +/- 0.0040 | 0.4031 | 0.1405 | 0.4411 |
| LightGBM | 0.8658 +/- 0.0041 | 0.4032 | 0.1411 | 0.4430 |
| Logistic Regression | 0.8642 +/- 0.0043 | 0.3907 | 0.1449 | 0.4570 |

XGBoost and LightGBM are essentially tied (0.8659 vs 0.8658 AUC, standard deviations overlap completely). XGBoost edges ahead slightly on Brier score (0.1405 vs 0.1411) and log loss (0.4411 vs 0.4430), meaning its predicted probabilities are marginally better calibrated.

What's notable is how close Logistic Regression gets (0.8642) — only 0.17 percentage points behind. With 115 features that include non-linear transforms, interaction terms, WoE encoding, and bucketed indicators, the linear model captures most of the signal. The tree models mainly add value in the tail: high-risk borrowers where complex interactions between delinquency history and credit utilization matter.

![ROC Curves](assets/roc_curves.png)

The average precision scores (~0.40) look low in absolute terms but that's expected with 6.7% positive rate. A random classifier would get ~0.067 AP, so all three models are roughly 6x better than random at identifying defaulters.

![Precision-Recall Curves](assets/precision_recall.png)

### Decile Analysis

The top decile captures borrowers with a ~36% default rate — over 5x the population average. The top 3 deciles together capture over 70% of all defaults. This is the kind of concentration a credit risk team would use to set review thresholds.

![Decile Analysis](assets/decile_analysis.png)

### KS Statistic

The Kolmogorov-Smirnov statistic measures the maximum separation between the cumulative distributions of defaulters and non-defaulters. A higher KS means the model does a better job of separating the two populations.

![KS Statistic](assets/ks_statistic.png)

---

## Feature Engineering

The raw dataset has 10 columns: revolving utilization, age, delinquency counts (30-59, 60-89, 90+ days), debt ratio, monthly income, open credit lines, real estate lines, and dependents.

The pipeline engineers 115 features from these:

- Delinquency severity scores weighting 90-day delinquencies 3x more than 30-day, escalation ratios (does a borrower progress from mild to severe?), per-credit-line delinquency rates, polynomial and log transforms
- Income transformations (log, square, sqrt), per-dependent and per-credit-line income, estimated monthly debt payments, disposable income, income brackets
- Utilization polynomials and bins (maxed out, high, moderate, low), debt ratio transforms and brackets, credit line counts and ratios
- Age polynomials and inverse transforms, age brackets, interactions with income/debt/utilization/delinquency
- Pairwise and three-way interactions — products and ratios between key features (utilization x debt, debt / income, income x age x lines)
- Composite risk flags combining multiple conditions (young + high utilization, low income + high debt, stable profile with no delinquencies + low debt + real estate)
- Weight of Evidence (WoE) encoding for the top 8 features by Information Value, a standard credit scoring technique
- Target encoding with 5-fold CV to avoid leakage
- Percentile ranks, z-scores, outlier flags, frequency encoding
- Missing value indicators — income missingness alone is a risk signal
- Financial stress and stability composite scores

Features are filtered by mutual information (top 85%), and highly correlated features (r > 0.98) are dropped.

![Feature Importance](assets/feature_importance.png)

---

## Hyperparameter Tuning

Both LightGBM and XGBoost are tuned using [Optuna](https://optuna.org/) with TPE (Tree-structured Parzen Estimator) sampling. Each model runs 40 trials over a 3-fold inner CV loop. The search space covers learning rate, tree structure (depth, leaves, min samples per leaf), regularization (L1, L2, min split gain / gamma), and subsampling (row and column).

Tuned LightGBM converged to moderate learning rate (0.040) with strong regularization (alpha=6.2, lambda=7.3) and 63 leaves capped at depth 4 — it prefers wide but shallow trees with heavy regularization to avoid overfitting on 6.7% positive rate. XGBoost similarly picked max_depth=4 with high gamma (1.56) and lambda (6.0), again favoring conservative settings.

The tuned parameters are saved in `results.json` and passed to the final 5-fold evaluation, so reported metrics reflect the actual tuned models.

---

## SHAP Explanations

SHAP values are computed on the best model to explain predictions at the individual level.

![SHAP Summary](assets/shap_summary.png)

The top feature by SHAP importance is `past_due_rank_x_util_rank` (an interaction between delinquency rank and utilization rank), followed by `total_financial_stress_woe`, `age_x_income`, and `delinquency_severity`. What's notable is that the engineered features (rank interactions, WoE encodings, composite scores) dominate the top of the list — the model is actually using them, not ignoring them in favor of raw columns.

The beeswarm plot shows direction: high revolving utilization pushes predictions toward default (positive SHAP), while high age pushes predictions away from default.

![SHAP Dependence](assets/shap_dependence.png)

### Permutation Importance

Permutation importance complements SHAP by measuring how much AUC drops when each feature is randomly shuffled. Features that rank high on both SHAP and permutation importance are the most reliably important.

![Permutation Importance](assets/permutation_importance.png)

---

## Cost-Sensitive Threshold

The default 0.5 threshold is meaningless for this problem. With 6.7% base rate, a model predicting "no default" for everyone would be 93.3% accurate. The cost analysis sweeps thresholds under different business scenarios:

| FN:FP Cost Ratio | Optimal Threshold | Interpretation |
| :--- | :--- | :--- |
| 1:1 | ~0.35 | Equal cost of errors |
| 5:1 | ~0.12 | Missing a default costs 5x a false alarm |
| 10:1 | ~0.08 | Typical lending — missed default is expensive |
| 50:1 | ~0.02 | Very conservative — flag nearly everyone risky |

In practice, a lending institution where a defaulted loan costs 10x the overhead of declining a good applicant would operate at threshold ~0.08, flagging about 20% of applicants for review.

![Cost Analysis](assets/cost_analysis.png)

---

## Calibration

Raw model probabilities are compared against observed default rates. The tree models are well-calibrated in the 0-10% range (where most predictions fall) but diverge at higher predicted probabilities where there's less data. Isotonic regression improves calibration slightly.

The practical implication: if the model says a borrower has a 5% chance of default, the observed default rate in that bucket is close to 5%. This matters when the probabilities themselves are used for pricing or risk-weighting, not just binary decisions.

![Calibration](assets/calibration.png)

## Learning Curves

The learning curves show that validation AUC plateaus around 80k-100k training samples. The gap between training and validation AUC is small (~0.01), suggesting the model is not significantly overfitting. More data might help marginally, but the bigger gains would come from richer features (e.g., time series of delinquency, bureau data) rather than more rows.

![Learning Curves](assets/learning_curves.png)

## Model Agreement

The scatter plots show how well the three models agree on individual predictions. LightGBM and XGBoost are highly correlated (r > 0.99), while Logistic Regression diverges somewhat in the tails — it's more conservative on extreme predictions.

![Model Agreement](assets/model_agreement.png)

![Score Distribution](assets/score_distribution.png)

![Threshold Analysis](assets/threshold_analysis.png)

![Prediction Stability](assets/prediction_stability.png)

![Confusion Matrix](assets/confusion_matrix.png)

---

## How to Run

```bash
pip install -r requirements.txt
python main.py              # full pipeline: download, features, tune, train, evaluate
python main.py --trials 20  # fewer Optuna trials for faster run
```

Needs [Kaggle API credentials](https://www.kaggle.com/docs/api). The full pipeline takes about 30 minutes because of hyperparameter tuning.

---

Requires Python 3.11.
