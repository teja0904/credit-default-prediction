import logging
import subprocess
import argparse
from config import DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def download_data():
    if (DATA_DIR / "cs-training.csv").exists():
        logger.info("Data already downloaded.")
        return

    logger.info("Downloading dataset from Kaggle...")
    DATA_DIR.mkdir(exist_ok=True)
    subprocess.run(
        "kaggle datasets download -d brycecf/give-me-some-credit-dataset "
        f"-p {DATA_DIR} --unzip",
        shell=True, check=True
    )
    logger.info("Done.")


def run_pipeline(n_trials=50):
    from features import load_data, build_feature_matrix
    from train import tune_lgbm, tune_xgb, ModelTrainer

    download_data()

    train_df, test_df = load_data()
    X, y = build_feature_matrix(train_df, test_df)

    lgbm_study = tune_lgbm(X, y, n_trials=n_trials)
    xgb_study = tune_xgb(X, y, n_trials=n_trials)

    trainer = ModelTrainer(
        X, y,
        lgbm_params=lgbm_study.best_params,
        xgb_params=xgb_study.best_params,
    )
    trainer.run_cv()
    trainer.generate_all_plots()

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit Default Prediction")
    parser.add_argument("--download-only", action="store_true", help="Only download data")
    parser.add_argument("--trials", type=int, default=50, help="Optuna trials per model")
    args = parser.parse_args()

    if args.download_only:
        download_data()
    else:
        run_pipeline(n_trials=args.trials)
