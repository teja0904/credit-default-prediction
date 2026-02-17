import logging
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from config import DATA_DIR, TARGET

logger = logging.getLogger(__name__)

COLUMN_MAP = {
    "Unnamed: 0": "id",
    "SeriousDlqin2yrs": TARGET,
    "RevolvingUtilizationOfUnsecuredLines": "revolving_util",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "past_due_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_lines",
    "NumberOfTimes90DaysLate": "past_due_90",
    "NumberRealEstateLoansOrLines": "real_estate_lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "past_due_60_89",
    "NumberOfDependents": "dependents",
}


def load_data():
    train = pd.read_csv(DATA_DIR / "cs-training.csv")
    test = pd.read_csv(DATA_DIR / "cs-test.csv")
    train = train.rename(columns=COLUMN_MAP)
    test = test.rename(columns=COLUMN_MAP)
    train = train.drop(columns=["id"])
    test = test.drop(columns=["id"])
    logger.info(f"  Train: {train.shape}, Test: {test.shape}")
    logger.info(f"  Default rate: {train[TARGET].mean():.3f}")
    return train, test


def clip_outliers(df):
    df = df.copy()

    df.loc[df["revolving_util"] > 2.0, "revolving_util"] = np.nan
    df.loc[df["debt_ratio"] > 10000, "debt_ratio"] = np.nan
    df.loc[df["monthly_income"] > 200000, "monthly_income"] = np.nan
    df.loc[df["age"] < 18, "age"] = np.nan
    df.loc[df["age"] > 100, "age"] = np.nan

    for col in ["past_due_30_59", "past_due_60_89", "past_due_90"]:
        df.loc[df[col] > 90, col] = np.nan

    df.loc[df["open_lines"] > 50, "open_lines"] = np.nan
    df.loc[df["real_estate_lines"] > 20, "real_estate_lines"] = np.nan
    df.loc[df["dependents"] > 10, "dependents"] = np.nan

    return df


def impute_missing(df):
    df = df.copy()

    df["income_missing"] = df["monthly_income"].isnull().astype(int)
    df["dependents_missing"] = df["dependents"].isnull().astype(int)
    df["revolving_util_missing"] = df["revolving_util"].isnull().astype(int)
    df["debt_ratio_missing"] = df["debt_ratio"].isnull().astype(int)

    df["monthly_income"] = df["monthly_income"].fillna(df["monthly_income"].median())
    df["dependents"] = df["dependents"].fillna(0)
    df["revolving_util"] = df["revolving_util"].fillna(df["revolving_util"].median())
    df["debt_ratio"] = df["debt_ratio"].fillna(df["debt_ratio"].median())

    return df


def delinquency_features(df):
    df = df.copy()

    df["total_past_due"] = df["past_due_30_59"] + df["past_due_60_89"] + df["past_due_90"]
    df["has_any_past_due"] = (df["total_past_due"] > 0).astype(int)
    df["has_severe_past_due"] = (df["past_due_90"] > 0).astype(int)
    df["has_moderate_past_due"] = (df["past_due_60_89"] > 0).astype(int)
    df["has_mild_past_due"] = (df["past_due_30_59"] > 0).astype(int)

    df["delinquency_severity"] = (
        df["past_due_30_59"] * 1 + df["past_due_60_89"] * 2 + df["past_due_90"] * 3
    )
    df["worst_delinquency"] = df[["past_due_30_59", "past_due_60_89", "past_due_90"]].max(axis=1)
    df["delinquency_types"] = (
        (df["past_due_30_59"] > 0).astype(int)
        + (df["past_due_60_89"] > 0).astype(int)
        + (df["past_due_90"] > 0).astype(int)
    )

    df["past_due_30_59_sq"] = df["past_due_30_59"] ** 2
    df["past_due_90_sq"] = df["past_due_90"] ** 2
    df["total_past_due_sq"] = df["total_past_due"] ** 2
    df["total_past_due_log"] = np.log1p(df["total_past_due"])

    df["severe_to_total_ratio"] = df["past_due_90"] / (df["total_past_due"] + 1)
    df["mild_to_total_ratio"] = df["past_due_30_59"] / (df["total_past_due"] + 1)
    df["escalation_ratio"] = df["past_due_90"] / (df["past_due_30_59"] + 1)

    df["past_due_per_line"] = df["total_past_due"] / (df["open_lines"] + 1)
    df["past_due_90_per_line"] = df["past_due_90"] / (df["open_lines"] + 1)

    return df


def income_features(df):
    df = df.copy()

    df["log_income"] = np.log1p(df["monthly_income"])
    df["annual_income"] = df["monthly_income"] * 12
    df["log_annual_income"] = np.log1p(df["annual_income"])
    df["income_sq"] = df["monthly_income"] ** 2
    df["income_sqrt"] = np.sqrt(df["monthly_income"])

    df["income_per_dependent"] = df["monthly_income"] / (df["dependents"] + 1)
    df["income_per_line"] = df["monthly_income"] / (df["open_lines"] + 1)
    df["income_per_real_estate"] = df["monthly_income"] / (df["real_estate_lines"] + 1)

    df["monthly_debt_payment"] = df["monthly_income"] * df["debt_ratio"]
    df["monthly_debt_payment"] = df["monthly_debt_payment"].clip(0, df["monthly_income"] * 5)
    df["disposable_income"] = df["monthly_income"] - df["monthly_debt_payment"]
    df["disposable_income_ratio"] = df["disposable_income"] / (df["monthly_income"] + 1)

    income_bins = [0, 2000, 4000, 6000, 8000, 12000, 20000, np.inf]
    income_labels = list(range(len(income_bins) - 1))
    df["income_bracket"] = pd.cut(df["monthly_income"], bins=income_bins, labels=income_labels).astype(float)

    df["high_income"] = (df["monthly_income"] > df["monthly_income"].quantile(0.75)).astype(int)
    df["low_income"] = (df["monthly_income"] < df["monthly_income"].quantile(0.25)).astype(int)

    return df


def credit_features(df):
    df = df.copy()

    df["total_lines"] = df["open_lines"] + df["real_estate_lines"]
    df["real_estate_ratio"] = df["real_estate_lines"] / (df["total_lines"] + 1)
    df["non_real_estate_lines"] = df["open_lines"] - df["real_estate_lines"]
    df["non_real_estate_lines"] = df["non_real_estate_lines"].clip(lower=0)

    df["revolving_util_sq"] = df["revolving_util"] ** 2
    df["revolving_util_log"] = np.log1p(df["revolving_util"])
    df["revolving_util_cubed"] = df["revolving_util"] ** 3

    df["high_util"] = (df["revolving_util"] > 0.8).astype(int)
    df["maxed_out"] = (df["revolving_util"] >= 1.0).astype(int)
    df["low_util"] = (df["revolving_util"] < 0.3).astype(int)
    df["moderate_util"] = ((df["revolving_util"] >= 0.3) & (df["revolving_util"] < 0.8)).astype(int)

    df["debt_ratio_log"] = np.log1p(df["debt_ratio"])
    df["debt_ratio_sq"] = df["debt_ratio"] ** 2
    df["high_debt_ratio"] = (df["debt_ratio"] > 1.0).astype(int)
    df["extreme_debt_ratio"] = (df["debt_ratio"] > 2.0).astype(int)

    debt_bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, np.inf]
    debt_labels = list(range(len(debt_bins) - 1))
    df["debt_ratio_bracket"] = pd.cut(df["debt_ratio"], bins=debt_bins, labels=debt_labels).astype(float)

    df["open_lines_sq"] = df["open_lines"] ** 2
    df["open_lines_log"] = np.log1p(df["open_lines"])
    df["many_lines"] = (df["open_lines"] > df["open_lines"].quantile(0.9)).astype(int)
    df["few_lines"] = (df["open_lines"] <= 2).astype(int)

    df["has_real_estate"] = (df["real_estate_lines"] > 0).astype(int)
    df["multiple_real_estate"] = (df["real_estate_lines"] >= 2).astype(int)

    return df


def age_features(df):
    df = df.copy()

    df["age_sq"] = df["age"] ** 2
    df["age_log"] = np.log1p(df["age"])
    df["age_inv"] = 1 / (df["age"] + 1)

    age_bins = [0, 25, 35, 45, 55, 65, 75, np.inf]
    age_labels = list(range(len(age_bins) - 1))
    df["age_bracket"] = pd.cut(df["age"], bins=age_bins, labels=age_labels).astype(float)

    df["is_young"] = (df["age"] < 30).astype(int)
    df["is_senior"] = (df["age"] >= 65).astype(int)
    df["is_middle_aged"] = ((df["age"] >= 35) & (df["age"] < 55)).astype(int)

    df["age_x_income"] = df["age"] * df["log_income"]
    df["age_x_debt_ratio"] = df["age"] * df["debt_ratio"]
    df["age_x_util"] = df["age"] * df["revolving_util"]
    df["age_x_lines"] = df["age"] * df["open_lines"]
    df["age_x_past_due"] = df["age"] * df["total_past_due"]

    return df


def interaction_features(df):
    df = df.copy()

    df["util_x_debt"] = df["revolving_util"] * df["debt_ratio"]
    df["util_x_income"] = df["revolving_util"] * df["log_income"]
    df["util_x_lines"] = df["revolving_util"] * df["open_lines"]
    df["util_x_past_due"] = df["revolving_util"] * df["total_past_due"]
    df["debt_x_income"] = df["debt_ratio"] * df["log_income"]
    df["debt_x_lines"] = df["debt_ratio"] * df["open_lines"]
    df["debt_x_past_due"] = df["debt_ratio"] * df["total_past_due"]
    df["income_x_lines"] = df["log_income"] * df["open_lines"]
    df["income_x_past_due"] = df["log_income"] * df["total_past_due"]
    df["lines_x_past_due"] = df["open_lines"] * df["total_past_due"]

    df["util_div_income"] = df["revolving_util"] / (df["log_income"] + 1)
    df["debt_div_income"] = df["debt_ratio"] / (df["log_income"] + 1)
    df["past_due_div_income"] = df["total_past_due"] / (df["log_income"] + 1)
    df["lines_div_income"] = df["open_lines"] / (df["log_income"] + 1)

    df["util_x_debt_x_past_due"] = df["revolving_util"] * df["debt_ratio"] * df["total_past_due"]
    df["income_x_age_x_lines"] = df["log_income"] * df["age"] * df["open_lines"]

    return df


def risk_indicator_features(df):
    df = df.copy()

    df["high_risk_delinquency"] = (
        (df["past_due_90"] >= 1) | (df["total_past_due"] >= 3)
    ).astype(int)

    df["high_risk_util"] = (df["revolving_util"] > 0.9).astype(int)
    df["high_risk_debt"] = (df["debt_ratio"] > 1.5).astype(int)

    df["risk_flag_count"] = (
        df["high_risk_delinquency"]
        + df["high_risk_util"]
        + df["high_risk_debt"]
        + (df["income_missing"]).astype(int)
    )

    df["low_income_high_debt"] = (
        (df["monthly_income"] < df["monthly_income"].quantile(0.25))
        & (df["debt_ratio"] > df["debt_ratio"].quantile(0.75))
    ).astype(int)

    df["young_high_util"] = (
        (df["age"] < 30) & (df["revolving_util"] > 0.8)
    ).astype(int)

    df["many_lines_no_real_estate"] = (
        (df["open_lines"] > df["open_lines"].quantile(0.75))
        & (df["real_estate_lines"] == 0)
    ).astype(int)

    df["senior_low_income"] = (
        (df["age"] >= 65) & (df["monthly_income"] < df["monthly_income"].quantile(0.25))
    ).astype(int)

    df["stable_profile"] = (
        (df["total_past_due"] == 0)
        & (df["revolving_util"] < 0.5)
        & (df["debt_ratio"] < 0.5)
        & (df["has_real_estate"] == 1)
    ).astype(int)

    df["risky_profile"] = (
        (df["total_past_due"] > 0)
        & (df["revolving_util"] > 0.7)
        & (df["debt_ratio"] > 0.8)
    ).astype(int)

    df["disposable_x_past_due"] = df["disposable_income"] * df["total_past_due"]
    df["income_bracket_x_severity"] = df["income_bracket"] * df["delinquency_severity"]
    df["age_bracket_x_severity"] = df["age_bracket"] * df["delinquency_severity"]
    df["util_bracket_x_debt_bracket"] = df.get("revolving_util_sq", 0) * df.get("debt_ratio_sq", 0)

    return df


def rank_features(df):
    df = df.copy()

    for col in ["revolving_util", "monthly_income", "debt_ratio", "age",
                 "total_past_due", "open_lines"]:
        df[f"{col}_rank"] = df[col].rank(pct=True)

    df["income_rank_x_util_rank"] = df["monthly_income_rank"] * df["revolving_util_rank"]
    df["age_rank_x_debt_rank"] = df["age_rank"] * df["debt_ratio_rank"]
    df["past_due_rank_x_util_rank"] = df["total_past_due_rank"] * df["revolving_util_rank"]

    return df


def neighbor_features(df):
    df = df.copy()

    for col in ["revolving_util", "monthly_income", "debt_ratio", "age"]:
        df[f"{col}_diff_from_mean"] = df[col] - df[col].mean()
        df[f"{col}_zscore"] = (df[col] - df[col].mean()) / (df[col].std() + 1e-8)
        df[f"{col}_abs_zscore"] = df[f"{col}_zscore"].abs()
        df[f"{col}_is_outlier"] = (df[f"{col}_abs_zscore"] > 3).astype(int)

    return df


def woe_encode(df, col, target, n_bins=10):
    df = df.copy()
    try:
        df[f"{col}_bin"] = pd.qcut(df[col], q=n_bins, duplicates="drop")
    except (ValueError, TypeError):
        df[f"{col}_bin"] = pd.cut(df[col], bins=n_bins, duplicates="drop")

    grouped = df.groupby(f"{col}_bin")[target].agg(["sum", "count"])
    grouped["non_event"] = grouped["count"] - grouped["sum"]
    total_event = grouped["sum"].sum()
    total_non_event = grouped["non_event"].sum()

    grouped["dist_event"] = grouped["sum"] / max(total_event, 1)
    grouped["dist_non_event"] = grouped["non_event"] / max(total_non_event, 1)
    grouped["dist_event"] = grouped["dist_event"].clip(lower=0.0001)
    grouped["dist_non_event"] = grouped["dist_non_event"].clip(lower=0.0001)
    grouped["woe"] = np.log(grouped["dist_non_event"] / grouped["dist_event"])
    grouped["iv_component"] = (grouped["dist_non_event"] - grouped["dist_event"]) * grouped["woe"]

    iv = grouped["iv_component"].sum()
    woe_map = grouped["woe"].to_dict()
    df[f"{col}_woe"] = df[f"{col}_bin"].map(woe_map).astype(float)
    df = df.drop(columns=[f"{col}_bin"])

    return df, iv


def compute_information_value(df, target):
    logger.info("Computing Information Value for all features...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target in numeric_cols:
        numeric_cols.remove(target)

    iv_results = {}
    for col in numeric_cols:
        if df[col].nunique() < 2:
            continue
        try:
            _, iv = woe_encode(df[[col, target]].dropna(), col, target, n_bins=10)
            iv_results[col] = iv
        except Exception:
            continue

    iv_df = pd.DataFrame(
        sorted(iv_results.items(), key=lambda x: x[1], reverse=True),
        columns=["feature", "iv"]
    )

    iv_df["predictive_power"] = pd.cut(
        iv_df["iv"],
        bins=[-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
        labels=["useless", "weak", "medium", "strong", "suspicious"]
    )

    strong = iv_df[iv_df["iv"] >= 0.1]
    logger.info(f"  Features with IV >= 0.1 (medium+): {len(strong)}")
    for _, row in iv_df.head(10).iterrows():
        logger.info(f"    {row['feature']}: IV={row['iv']:.4f} ({row['predictive_power']})")

    return iv_df


def add_woe_features(df, target, top_n=8):
    logger.info("Adding WoE-encoded features...")
    iv_df = compute_information_value(df, target)
    top_features = iv_df.head(top_n)["feature"].tolist()

    for col in top_features:
        if col in df.columns and df[col].nunique() >= 3:
            df, _ = woe_encode(df, col, target, n_bins=10)

    woe_cols = [c for c in df.columns if c.endswith("_woe")]
    logger.info(f"  Added {len(woe_cols)} WoE features")
    return df


def frequency_encode(df, cols):
    df = df.copy()
    for col in cols:
        freq = df[col].value_counts(normalize=True)
        df[f"{col}_freq"] = df[col].map(freq)
    return df


def target_encode_cv(df, col, target, n_folds=5, smoothing=10):
    df = df.copy()
    global_mean = df[target].mean()
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    df[f"{col}_target_enc"] = np.nan
    for train_idx, val_idx in kf.split(df):
        train_part = df.iloc[train_idx]
        stats = train_part.groupby(col)[target].agg(["mean", "count"])
        smooth = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
        df.loc[df.index[val_idx], f"{col}_target_enc"] = df.iloc[val_idx][col].map(smooth)

    df[f"{col}_target_enc"] = df[f"{col}_target_enc"].fillna(global_mean)
    return df


def ratio_features(df):
    df = df.copy()

    df["util_to_debt_ratio"] = df["revolving_util"] / (df["debt_ratio"] + 0.01)
    df["income_to_debt_payment"] = df["monthly_income"] / (df["monthly_debt_payment"] + 1)
    df["delinquency_to_income"] = df["total_past_due"] / (df["monthly_income"] + 1)
    df["lines_to_age"] = df["open_lines"] / (df["age"] + 1)
    df["real_estate_to_income"] = df["real_estate_lines"] / (df["monthly_income"] / 1000 + 1)
    df["severity_to_lines"] = df["delinquency_severity"] / (df["open_lines"] + 1)
    df["debt_burden"] = df["monthly_debt_payment"] / (df["annual_income"] + 1)
    df["util_per_line"] = df["revolving_util"] / (df["open_lines"] + 1)
    df["income_growth_proxy"] = df["age"] * df["log_income"]
    df["leverage_ratio"] = (df["revolving_util"] * df["debt_ratio"]) / (df["log_income"] + 1)

    df["dependents_per_income"] = df["dependents"] / (df["monthly_income"] / 1000 + 1)
    df["total_financial_stress"] = (
        df["revolving_util"] * 0.3
        + df["debt_ratio"].clip(0, 5) * 0.3
        + (df["total_past_due"] > 0).astype(float) * 0.4
    )
    df["stability_score"] = (
        (1 - df["revolving_util"].clip(0, 1)) * 0.25
        + (1 - df["debt_ratio"].clip(0, 2) / 2) * 0.25
        + (df["has_real_estate"]) * 0.25
        + (1 - df["has_any_past_due"]) * 0.25
    )

    return df


def select_by_mutual_info(X, y, top_pct=0.9):
    logger.info("Running mutual information feature selection...")
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median")
    X_filled = pd.DataFrame(imp.fit_transform(X), columns=X.columns)

    mi = mutual_info_classif(X_filled, y, random_state=42, n_neighbors=5)
    mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)

    threshold = mi_series.quantile(1 - top_pct)
    selected = mi_series[mi_series >= threshold].index.tolist()
    dropped = mi_series[mi_series < threshold].index.tolist()

    logger.info(f"  MI scores: top={mi_series.iloc[0]:.4f}, median={mi_series.median():.4f}")
    logger.info(f"  Keeping {len(selected)} features, dropping {len(dropped)} low-MI features")
    for feat in mi_series.head(10).index:
        logger.info(f"    {feat}: {mi_series[feat]:.4f}")

    return selected, mi_series


def build_feature_matrix(train_df, test_df=None):
    logger.info("Building features...")

    if test_df is not None:
        combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
        train_len = len(train_df)
    else:
        combined = train_df.copy()
        train_len = len(train_df)

    combined = clip_outliers(combined)
    combined = impute_missing(combined)
    combined = delinquency_features(combined)
    combined = income_features(combined)
    combined = credit_features(combined)
    combined = age_features(combined)
    combined = interaction_features(combined)
    combined = risk_indicator_features(combined)
    combined = rank_features(combined)
    combined = neighbor_features(combined)
    combined = ratio_features(combined)

    combined = frequency_encode(combined, ["income_bracket", "age_bracket", "debt_ratio_bracket"])

    train_part = combined.iloc[:train_len].copy()
    combined = add_woe_features(combined, TARGET, top_n=8)

    for col in ["income_bracket", "age_bracket"]:
        combined = target_encode_cv(combined, col, TARGET, n_folds=5)

    train = combined.iloc[:train_len].copy()
    y = train[TARGET].astype(int)
    X = train.drop(columns=[TARGET])

    for col in X.columns:
        if X[col].dtype.name == "category":
            X[col] = X[col].astype(float)

    inf_mask = np.isinf(X.select_dtypes(include=[np.number]))
    X[inf_mask] = np.nan

    nunique = X.nunique()
    constant_cols = nunique[nunique <= 1].index.tolist()
    if constant_cols:
        logger.info(f"  Dropping {len(constant_cols)} constant columns")
        X = X.drop(columns=constant_cols)

    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr = [col for col in upper.columns if any(upper[col] > 0.98)]
    if high_corr:
        logger.info(f"  Dropping {len(high_corr)} highly correlated columns")
        X = X.drop(columns=high_corr)

    selected, mi_scores = select_by_mutual_info(X, y, top_pct=0.85)
    X = X[selected]

    logger.info(f"  Final: {X.shape[0]} rows, {X.shape[1]} features")
    logger.info(f"  Positive rate: {y.mean():.4f}")
    return X, y
