import logging
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve, confusion_matrix,
    f1_score, log_loss
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.impute import SimpleImputer
import lightgbm as lgb
import xgboost as xgb
import optuna
import shap

from config import ASSETS_DIR, RANDOM_STATE, N_FOLDS

logger = logging.getLogger(__name__)
ASSETS_DIR.mkdir(exist_ok=True)
sns.set_style("whitegrid")
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def tune_lgbm(X, y, n_trials=50):
    logger.info(f"Tuning LightGBM ({n_trials} trials)...")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scale_pos = (y == 0).sum() / max((y == 1).sum(), 1)

    def objective(trial):
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbose": -1,
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
            "scale_pos_weight": scale_pos,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 96),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0, 1.0),
        }

        scores = []
        for train_idx, val_idx in skf.split(X, y):
            dtrain = lgb.Dataset(X.iloc[train_idx], y.iloc[train_idx])
            dval = lgb.Dataset(X.iloc[val_idx], y.iloc[val_idx], reference=dtrain)
            model = lgb.train(
                params, dtrain, num_boost_round=1000,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )
            preds = model.predict(X.iloc[val_idx])
            scores.append(roc_auc_score(y.iloc[val_idx], preds))

        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)
    logger.info(f"  Best AUC: {study.best_value:.4f}")
    logger.info(f"  Best params: { {k: round(v, 4) if isinstance(v, float) else v for k, v in study.best_params.items()} }")
    return study


def tune_xgb(X, y, n_trials=50):
    logger.info(f"Tuning XGBoost ({n_trials} trials)...")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scale_pos = (y == 0).sum() / max((y == 1).sum(), 1)

    def objective(trial):
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "verbosity": 0,
            "random_state": RANDOM_STATE,
            "scale_pos_weight": scale_pos,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_int("min_child_weight", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "gamma": trial.suggest_float("gamma", 0, 2.0),
        }

        scores = []
        for train_idx, val_idx in skf.split(X, y):
            dtrain = xgb.DMatrix(X.iloc[train_idx], label=y.iloc[train_idx])
            dval = xgb.DMatrix(X.iloc[val_idx], label=y.iloc[val_idx])
            model = xgb.train(
                params, dtrain, num_boost_round=1000,
                evals=[(dval, "val")], early_stopping_rounds=50,
                verbose_eval=False,
            )
            preds = model.predict(dval)
            scores.append(roc_auc_score(y.iloc[val_idx], preds))

        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)
    logger.info(f"  Best AUC: {study.best_value:.4f}")
    return study


class ModelTrainer:
    def __init__(self, X, y, lgbm_params=None, xgb_params=None):
        self.X = X
        self.y = y
        self.lgbm_params = lgbm_params or {}
        self.xgb_params = xgb_params or {}
        self.results = {}
        self.fold_predictions = {}
        self.feature_importances = {}
        self.models = {}

    def _train_lgbm(self, X_train, y_train, X_val, y_val):
        scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        params = {
            "objective": "binary", "metric": "auc",
            "verbose": -1, "n_jobs": -1,
            "random_state": RANDOM_STATE,
            "scale_pos_weight": scale_pos,
            **self.lgbm_params,
        }

        dtrain = lgb.Dataset(X_train, y_train)
        dval = lgb.Dataset(X_val, y_val, reference=dtrain)
        model = lgb.train(
            params, dtrain, num_boost_round=2000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
        )
        preds = model.predict(X_val)
        importance = dict(zip(model.feature_name(), model.feature_importance(importance_type="gain")))
        return preds, importance, model

    def _train_xgb(self, X_train, y_train, X_val, y_val):
        scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        params = {
            "objective": "binary:logistic", "eval_metric": "auc",
            "tree_method": "hist", "verbosity": 0,
            "random_state": RANDOM_STATE,
            "scale_pos_weight": scale_pos,
            **self.xgb_params,
        }

        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)
        model = xgb.train(
            params, dtrain, num_boost_round=2000,
            evals=[(dval, "val")], early_stopping_rounds=100,
            verbose_eval=False,
        )
        preds = model.predict(dval)
        importance = model.get_score(importance_type="gain")
        return preds, importance, model

    def _train_logistic(self, X_train, y_train, X_val, y_val):
        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train_imp)
        X_val_sc = scaler.transform(X_val_imp)

        model = LogisticRegression(
            C=0.01, max_iter=1000, class_weight="balanced",
            solver="saga", penalty="l2",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        model.fit(X_train_sc, y_train)
        preds = model.predict_proba(X_val_sc)[:, 1]
        importance = dict(zip(self.X.columns.tolist(), np.abs(model.coef_[0])))
        return preds, importance, model

    def run_cv(self):
        logger.info(f"Running {N_FOLDS}-fold CV...")
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        train_fns = {
            "lgbm": self._train_lgbm,
            "xgb": self._train_xgb,
            "logistic": self._train_logistic,
        }

        for name in train_fns:
            self.results[name] = {"auc": [], "ap": [], "brier": [], "logloss": []}
            self.fold_predictions[name] = np.zeros(len(self.y))
            self.feature_importances[name] = {}

        for fold, (train_idx, val_idx) in enumerate(skf.split(self.X, self.y)):
            X_train, y_train = self.X.iloc[train_idx], self.y.iloc[train_idx]
            X_val, y_val = self.X.iloc[val_idx], self.y.iloc[val_idx]

            logger.info(f"  Fold {fold + 1}/{N_FOLDS} — "
                        f"train: {len(train_idx)}, val: {len(val_idx)}, "
                        f"pos_rate: {y_train.mean():.3f}")

            for name, fn in train_fns.items():
                preds, importance, model = fn(X_train, y_train, X_val, y_val)
                self.fold_predictions[name][val_idx] = preds

                if fold == N_FOLDS - 1:
                    self.models[name] = model

                auc = roc_auc_score(y_val, preds)
                ap = average_precision_score(y_val, preds)
                brier = brier_score_loss(y_val, preds)
                ll = log_loss(y_val, preds)

                self.results[name]["auc"].append(auc)
                self.results[name]["ap"].append(ap)
                self.results[name]["brier"].append(brier)
                self.results[name]["logloss"].append(ll)

                for feat, imp in importance.items():
                    self.feature_importances[name][feat] = (
                        self.feature_importances[name].get(feat, 0) + imp / N_FOLDS
                    )

                logger.info(f"    {name}: AUC={auc:.4f}, AP={ap:.4f}, LogLoss={ll:.4f}")

        self._print_summary()

    def _print_summary(self):
        logger.info("Results:")
        rows = []
        for name, m in self.results.items():
            rows.append({
                "model": name,
                "auc_mean": np.mean(m["auc"]), "auc_std": np.std(m["auc"]),
                "ap_mean": np.mean(m["ap"]),
                "brier_mean": np.mean(m["brier"]),
                "logloss_mean": np.mean(m["logloss"]),
            })
        df = pd.DataFrame(rows).sort_values("auc_mean", ascending=False)
        for _, row in df.iterrows():
            logger.info(
                f"  {row['model']:12s}  AUC: {row['auc_mean']:.4f} ± {row['auc_std']:.4f}  "
                f"AP: {row['ap_mean']:.4f}  Brier: {row['brier_mean']:.4f}  "
                f"LogLoss: {row['logloss_mean']:.4f}"
            )
        self.best_model = df.iloc[0]["model"]
        logger.info(f"  Best: {self.best_model}")

    def plot_roc_curves(self):
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = {"lgbm": "#2c3e50", "xgb": "#e74c3c", "logistic": "#27ae60"}
        for name in self.results:
            preds = self.fold_predictions[name]
            fpr, tpr, _ = roc_curve(self.y, preds)
            auc = roc_auc_score(self.y, preds)
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})",
                    color=colors.get(name, "#333"), linewidth=2)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_precision_recall(self):
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = {"lgbm": "#2c3e50", "xgb": "#e74c3c", "logistic": "#27ae60"}
        for name in self.results:
            preds = self.fold_predictions[name]
            prec, rec, _ = precision_recall_curve(self.y, preds)
            ap = average_precision_score(self.y, preds)
            ax.plot(rec, prec, label=f"{name} (AP={ap:.4f})",
                    color=colors.get(name, "#333"), linewidth=2)
        baseline = self.y.mean()
        ax.axhline(baseline, color="gray", linestyle="--", alpha=0.5, label=f"baseline ({baseline:.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curves")
        ax.legend()
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "precision_recall.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_calibration(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = {"lgbm": "#2c3e50", "xgb": "#e74c3c", "logistic": "#27ae60"}

        for name in self.results:
            preds = self.fold_predictions[name]
            prob_true, prob_pred = calibration_curve(self.y, preds, n_bins=15, strategy="quantile")
            axes[0].plot(prob_pred, prob_true, marker="o", label=name,
                         color=colors.get(name, "#333"), linewidth=2, markersize=4)
        axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
        axes[0].set_xlabel("Mean Predicted Probability")
        axes[0].set_ylabel("Observed Frequency")
        axes[0].set_title("Before Calibration")
        axes[0].legend()

        calibrated_preds = self._calibrate_predictions()
        for name in calibrated_preds:
            preds = calibrated_preds[name]
            prob_true, prob_pred = calibration_curve(self.y, preds, n_bins=15, strategy="quantile")
            axes[1].plot(prob_pred, prob_true, marker="o", label=name,
                         color=colors.get(name, "#333"), linewidth=2, markersize=4)
        axes[1].plot([0, 1], [0, 1], "k--", alpha=0.3)
        axes[1].set_xlabel("Mean Predicted Probability")
        axes[1].set_ylabel("Observed Frequency")
        axes[1].set_title("After Isotonic Calibration")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "calibration.png", dpi=150, bbox_inches="tight")
        plt.close()

    def _calibrate_predictions(self):
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        calibrated = {}

        for name in self.results:
            raw_preds = self.fold_predictions[name]
            cal_preds = np.zeros(len(self.y))

            for train_idx, val_idx in skf.split(self.X, self.y):
                from sklearn.isotonic import IsotonicRegression
                ir = IsotonicRegression(out_of_bounds="clip")
                ir.fit(raw_preds[train_idx], self.y.iloc[train_idx])
                cal_preds[val_idx] = ir.predict(raw_preds[val_idx])

            calibrated[name] = cal_preds
            brier_before = brier_score_loss(self.y, raw_preds)
            brier_after = brier_score_loss(self.y, cal_preds)
            logger.info(f"  {name} calibration: Brier {brier_before:.4f} -> {brier_after:.4f}")

        return calibrated

    def plot_score_distribution(self):
        fig, axes = plt.subplots(1, len(self.results), figsize=(5 * len(self.results), 4))
        if len(self.results) == 1:
            axes = [axes]
        for ax, name in zip(axes, self.results):
            preds = self.fold_predictions[name]
            ax.hist(preds[self.y == 0], bins=50, alpha=0.6, label="no default",
                    color="#2c3e50", density=True)
            ax.hist(preds[self.y == 1], bins=50, alpha=0.6, label="default",
                    color="#e74c3c", density=True)
            ax.set_title(name)
            ax.set_xlabel("Predicted Probability")
            ax.legend()
        plt.suptitle("Score Distribution by Class", y=1.02)
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "score_distribution.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_feature_importance(self, top_n=30):
        fig, axes = plt.subplots(1, 2, figsize=(14, 8))
        tree_models = [m for m in ["lgbm", "xgb"] if m in self.feature_importances]
        for ax, name in zip(axes, tree_models):
            imp = self.feature_importances[name]
            imp_df = pd.DataFrame(
                sorted(imp.items(), key=lambda x: x[1], reverse=True)[:top_n],
                columns=["feature", "importance"]
            )
            ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="#2c3e50")
            ax.set_title(f"{name} — Top {top_n} Features (gain)")
            ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_shap_analysis(self):
        logger.info("Computing SHAP values...")
        model = self.models.get("lgbm")
        if model is None:
            return

        sample = self.X.sample(n=min(5000, len(self.X)), random_state=RANDOM_STATE)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        plt.sca(axes[0])
        shap.summary_plot(shap_values, sample, plot_type="bar", max_display=20, show=False)
        axes[0].set_title("SHAP Feature Importance (mean |SHAP|)")

        plt.sca(axes[1])
        shap.summary_plot(shap_values, sample, max_display=20, show=False)
        axes[1].set_title("SHAP Value Distribution")

        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved shap_summary.png")

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        top_features = pd.Series(np.abs(shap_values).mean(axis=0),
                                  index=sample.columns).nlargest(6).index

        for ax, feat in zip(axes.flat, top_features):
            shap.dependence_plot(feat, shap_values, sample, ax=ax, show=False,
                                 interaction_index=None)
            ax.set_title(feat, fontsize=10)

        plt.suptitle("SHAP Dependence Plots — Top 6 Features", y=1.01)
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "shap_dependence.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved shap_dependence.png")

    def plot_cost_analysis(self):
        preds = self.fold_predictions[self.best_model]

        cost_ratios = [1, 2, 5, 10, 20, 50]
        thresholds = np.arange(0.01, 0.95, 0.005)

        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for ax, fn_cost_ratio in zip(axes.flat, cost_ratios):
            costs = []
            for t in thresholds:
                y_pred = (preds > t).astype(int)
                fp = ((y_pred == 1) & (self.y == 0)).sum()
                fn = ((y_pred == 0) & (self.y == 1)).sum()
                total_cost = fp * 1 + fn * fn_cost_ratio
                costs.append(total_cost)

            costs = np.array(costs)
            best_idx = np.argmin(costs)

            ax.plot(thresholds, costs / 1000, color="#2c3e50", linewidth=2)
            ax.axvline(thresholds[best_idx], color="#e74c3c", linestyle="--", alpha=0.7)
            ax.set_title(f"FN:FP cost = {fn_cost_ratio}:1\nBest t={thresholds[best_idx]:.3f}")
            ax.set_xlabel("Threshold")
            ax.set_ylabel("Total Cost (×1000)")

        plt.suptitle(f"Cost-Sensitive Threshold — {self.best_model}", y=1.01)
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "cost_analysis.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved cost_analysis.png")

    def plot_confusion_matrix(self, threshold=0.5):
        preds = self.fold_predictions[self.best_model]
        y_pred = (preds > threshold).astype(int)
        cm = confusion_matrix(self.y, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=ax,
                    xticklabels=["no default", "default"],
                    yticklabels=["no default", "default"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {self.best_model} (threshold={threshold})")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_threshold_analysis(self):
        preds = self.fold_predictions[self.best_model]
        thresholds = np.arange(0.02, 0.8, 0.005)

        metrics = {"f1": [], "precision": [], "recall": [], "predicted_rate": []}
        for t in thresholds:
            y_pred = (preds > t).astype(int)
            tp = ((y_pred == 1) & (self.y == 1)).sum()
            fp = ((y_pred == 1) & (self.y == 0)).sum()
            fn = ((y_pred == 0) & (self.y == 1)).sum()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            metrics["f1"].append(f1)
            metrics["precision"].append(prec)
            metrics["recall"].append(rec)
            metrics["predicted_rate"].append(y_pred.mean())

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(thresholds, metrics["f1"], label="F1", linewidth=2, color="#2c3e50")
        ax.plot(thresholds, metrics["precision"], label="Precision", linewidth=2, color="#27ae60")
        ax.plot(thresholds, metrics["recall"], label="Recall", linewidth=2, color="#e74c3c")
        ax.plot(thresholds, metrics["predicted_rate"], label="Predicted default rate",
                linewidth=1.5, color="#7f8c8d", linestyle="--")

        best_idx = np.argmax(metrics["f1"])
        ax.axvline(thresholds[best_idx], color="gray", linestyle=":", alpha=0.5)
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_title(f"Threshold Analysis — {self.best_model}")
        ax.legend()
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "threshold_analysis.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"  Best F1={metrics['f1'][best_idx]:.3f} at threshold={thresholds[best_idx]:.3f}")

    def plot_learning_curves(self):
        logger.info("Computing learning curves...")

        imputer = SimpleImputer(strategy="median")
        X_imp = pd.DataFrame(imputer.fit_transform(self.X), columns=self.X.columns)

        model = lgb.LGBMClassifier(
            n_estimators=200, **self.lgbm_params,
            scale_pos_weight=(self.y == 0).sum() / max((self.y == 1).sum(), 1),
            verbose=-1, random_state=RANDOM_STATE, n_jobs=-1,
        )

        train_sizes, train_scores, val_scores = learning_curve(
            model, X_imp, self.y,
            train_sizes=np.linspace(0.1, 1.0, 8),
            cv=3, scoring="roc_auc",
            n_jobs=-1, random_state=RANDOM_STATE,
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#2c3e50",
                linewidth=2, label="Training AUC")
        ax.fill_between(train_sizes,
                         train_scores.mean(axis=1) - train_scores.std(axis=1),
                         train_scores.mean(axis=1) + train_scores.std(axis=1),
                         alpha=0.1, color="#2c3e50")
        ax.plot(train_sizes, val_scores.mean(axis=1), "o-", color="#e74c3c",
                linewidth=2, label="Validation AUC")
        ax.fill_between(train_sizes,
                         val_scores.mean(axis=1) - val_scores.std(axis=1),
                         val_scores.mean(axis=1) + val_scores.std(axis=1),
                         alpha=0.1, color="#e74c3c")
        ax.set_xlabel("Training Set Size")
        ax.set_ylabel("AUC")
        ax.set_title("Learning Curves — LightGBM")
        ax.legend()
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "learning_curves.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved learning_curves.png")

    def save_results(self):
        summary = {}
        for name, m in self.results.items():
            summary[name] = {
                "auc": f"{np.mean(m['auc']):.4f} +/- {np.std(m['auc']):.4f}",
                "avg_precision": f"{np.mean(m['ap']):.4f}",
                "brier_score": f"{np.mean(m['brier']):.4f}",
                "log_loss": f"{np.mean(m['logloss']):.4f}",
            }
        summary["best_model"] = self.best_model
        summary["n_folds"] = N_FOLDS
        summary["n_features"] = self.X.shape[1]
        summary["n_samples"] = self.X.shape[0]
        summary["positive_rate"] = f"{self.y.mean():.4f}"
        summary["lgbm_tuned_params"] = self.lgbm_params
        summary["xgb_tuned_params"] = self.xgb_params

        path = ASSETS_DIR / "results.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info("Saved results.json")

    def plot_decile_analysis(self):
        preds = self.fold_predictions[self.best_model]
        df = pd.DataFrame({"pred": preds, "actual": self.y.values})
        df["decile"] = pd.qcut(df["pred"], 10, labels=False, duplicates="drop")
        df["decile"] = 10 - df["decile"]

        decile_stats = df.groupby("decile").agg(
            count=("actual", "count"),
            n_defaults=("actual", "sum"),
            avg_pred=("pred", "mean"),
            min_pred=("pred", "min"),
            max_pred=("pred", "max"),
        )
        decile_stats["default_rate"] = decile_stats["n_defaults"] / decile_stats["count"]
        decile_stats["cum_defaults"] = decile_stats["n_defaults"].cumsum()
        decile_stats["cum_total"] = decile_stats["count"].cumsum()
        decile_stats["cum_default_rate"] = decile_stats["cum_defaults"] / decile_stats["cum_total"]
        decile_stats["pct_defaults_captured"] = (
            decile_stats["cum_defaults"] / decile_stats["n_defaults"].sum() * 100
        )
        decile_stats["lift"] = decile_stats["default_rate"] / self.y.mean()
        decile_stats["cum_lift"] = decile_stats["cum_default_rate"] / self.y.mean()

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        axes[0].bar(decile_stats.index, decile_stats["default_rate"] * 100, color="#2c3e50")
        axes[0].axhline(self.y.mean() * 100, color="#e74c3c", linestyle="--", label="baseline")
        axes[0].set_xlabel("Decile (1=highest risk)")
        axes[0].set_ylabel("Default Rate (%)")
        axes[0].set_title("Default Rate by Decile")
        axes[0].legend()

        axes[1].plot(decile_stats.index, decile_stats["pct_defaults_captured"],
                     "o-", color="#2c3e50", linewidth=2)
        axes[1].plot(decile_stats.index, np.linspace(10, 100, len(decile_stats)),
                     "k--", alpha=0.3, label="random")
        axes[1].set_xlabel("Decile")
        axes[1].set_ylabel("% Defaults Captured")
        axes[1].set_title("Cumulative Gain Chart")
        axes[1].legend()

        axes[2].bar(decile_stats.index, decile_stats["lift"], color="#2c3e50")
        axes[2].axhline(1.0, color="#e74c3c", linestyle="--")
        axes[2].set_xlabel("Decile")
        axes[2].set_ylabel("Lift")
        axes[2].set_title("Lift by Decile")

        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "decile_analysis.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved decile_analysis.png")
        logger.info(f"  Top decile: {decile_stats.iloc[0]['default_rate']:.1%} default rate "
                     f"(lift = {decile_stats.iloc[0]['lift']:.1f}x)")
        logger.info(f"  Top 3 deciles capture {decile_stats.iloc[2]['pct_defaults_captured']:.0f}% of defaults")

    def compute_ks_statistic(self):
        preds = self.fold_predictions[self.best_model]
        pos = preds[self.y == 1]
        neg = preds[self.y == 0]

        thresholds = np.sort(np.unique(preds))
        if len(thresholds) > 1000:
            thresholds = np.linspace(preds.min(), preds.max(), 1000)

        ks_vals = []
        cum_pos_rates = []
        cum_neg_rates = []
        for t in thresholds:
            tpr = (pos <= t).mean()
            fpr = (neg <= t).mean()
            ks_vals.append(abs(tpr - fpr))
            cum_pos_rates.append(tpr)
            cum_neg_rates.append(fpr)

        ks_stat = max(ks_vals)
        ks_idx = np.argmax(ks_vals)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(thresholds, cum_pos_rates, label="Default CDF", color="#e74c3c", linewidth=2)
        ax.plot(thresholds, cum_neg_rates, label="Non-default CDF", color="#2c3e50", linewidth=2)
        ax.fill_between(thresholds, cum_pos_rates, cum_neg_rates, alpha=0.1, color="gray")
        ax.axvline(thresholds[ks_idx], color="gray", linestyle=":", alpha=0.7)
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Cumulative Distribution")
        ax.set_title(f"KS Statistic — {self.best_model} (KS = {ks_stat:.4f})")
        ax.legend()
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "ks_statistic.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"  KS statistic: {ks_stat:.4f} at threshold {thresholds[ks_idx]:.4f}")
        return ks_stat

    def plot_permutation_importance(self, n_repeats=5):
        logger.info("Computing permutation importance...")
        from sklearn.inspection import permutation_importance
        from sklearn.impute import SimpleImputer

        imputer = SimpleImputer(strategy="median")
        X_imp = pd.DataFrame(imputer.fit_transform(self.X), columns=self.X.columns)

        model = lgb.LGBMClassifier(
            n_estimators=200, **self.lgbm_params,
            scale_pos_weight=(self.y == 0).sum() / max((self.y == 1).sum(), 1),
            verbose=-1, random_state=RANDOM_STATE, n_jobs=-1,
        )
        model.fit(X_imp, self.y)

        result = permutation_importance(
            model, X_imp, self.y,
            n_repeats=n_repeats, random_state=RANDOM_STATE,
            scoring="roc_auc", n_jobs=-1,
        )

        perm_df = pd.DataFrame({
            "feature": self.X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }).sort_values("importance_mean", ascending=False).head(25)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(perm_df["feature"][::-1], perm_df["importance_mean"][::-1], color="#2c3e50",
                xerr=perm_df["importance_std"][::-1], capsize=2)
        ax.set_xlabel("Mean AUC Decrease")
        ax.set_title("Permutation Importance — Top 25 Features")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "permutation_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved permutation_importance.png")

    def plot_model_agreement(self):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        model_names = list(self.fold_predictions.keys())

        pairs = [(model_names[0], model_names[1]),
                 (model_names[0], model_names[2]),
                 (model_names[1], model_names[2])]

        for ax, (m1, m2) in zip(axes, pairs):
            p1 = self.fold_predictions[m1]
            p2 = self.fold_predictions[m2]
            corr = np.corrcoef(p1, p2)[0, 1]
            ax.scatter(p1, p2, alpha=0.02, s=2, color="#2c3e50")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
            ax.set_xlabel(f"{m1} predicted prob")
            ax.set_ylabel(f"{m2} predicted prob")
            ax.set_title(f"r = {corr:.4f}")

        plt.suptitle("Model Agreement — Predicted Probabilities", y=1.02)
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "model_agreement.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved model_agreement.png")

    def plot_prediction_stability(self):
        logger.info("Computing prediction stability across folds...")
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_preds_all = np.zeros((len(self.y), N_FOLDS))

        for fold, (train_idx, val_idx) in enumerate(skf.split(self.X, self.y)):
            X_train, y_train = self.X.iloc[train_idx], self.y.iloc[train_idx]
            X_val = self.X.iloc[val_idx]
            preds, _, _ = self._train_lgbm(X_train, y_train, X_val, self.y.iloc[val_idx])
            fold_preds_all[val_idx, fold] = preds

        fold_preds_nonzero = np.where(fold_preds_all == 0, np.nan, fold_preds_all)
        pred_std = np.nanstd(fold_preds_nonzero, axis=1)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].hist(pred_std[pred_std > 0], bins=50, color="#2c3e50", edgecolor="white")
        axes[0].set_xlabel("Std of Predicted Probability Across Folds")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Prediction Stability")

        main_preds = self.fold_predictions[self.best_model]
        axes[1].scatter(main_preds, pred_std, alpha=0.02, s=2, color="#2c3e50")
        axes[1].set_xlabel("Predicted Probability")
        axes[1].set_ylabel("Prediction Std")
        axes[1].set_title("Instability vs Predicted Score")

        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "prediction_stability.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved prediction_stability.png")

    def generate_all_plots(self):
        self.plot_roc_curves()
        self.plot_precision_recall()
        self.plot_calibration()
        self.plot_score_distribution()
        self.plot_feature_importance()
        self.plot_confusion_matrix()
        self.plot_threshold_analysis()
        self.plot_cost_analysis()
        self.plot_shap_analysis()
        self.plot_decile_analysis()
        self.compute_ks_statistic()
        self.plot_permutation_importance()
        self.plot_model_agreement()
        self.plot_prediction_stability()
        self.plot_learning_curves()
        self.save_results()
        logger.info("All plots saved.")
