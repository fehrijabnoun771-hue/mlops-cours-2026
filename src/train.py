# Fichier : src/train.py
"""Entraîne un modèle de scoring et trace le run dans MLflow (expérience « scoring »)."""

import argparse
import gc
import hashlib
import os
import shutil
from importlib.metadata import version
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.dataset_config import DatasetConfig, load_config

EXPERIMENT = "scoring"
TRAIN_CSV = Path("data/processed/train.csv")
TEST_CSV = Path("data/processed/test.csv")
MODEL_DIR = Path("models/model")

MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}

MODEL_PARAMS = {
    "dummy": [],
    "logistic_regression": ["C", "class_weight"],
    "random_forest": ["n_estimators", "max_depth", "class_weight"],
    "gradient_boosting": ["n_estimators", "max_depth", "learning_rate"],
}

SKOPS_TRUSTED_TYPES = ["numpy.dtype", "sklearn.tree._tree.Tree"]
PIP_REQUIREMENTS = [f"{p}=={version(p)}" for p in ("scikit-learn", "skops", "pandas", "numpy")]


def none_or(cast):
    return lambda value: None if str(value).lower() == "none" else cast(value)


def parse_args() -> argparse.Namespace:
    defaults = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["train"]
    parser = argparse.ArgumentParser(description="Entraîne un modèle et le trace dans MLflow")
    parser.add_argument("--model", choices=list(MODELS), default=defaults["model"])
    parser.add_argument("--C", type=float, default=defaults["C"])
    parser.add_argument("--class-weight", type=none_or(str), default=defaults["class_weight"])
    parser.add_argument("--n-estimators", type=int, default=defaults["n_estimators"])
    parser.add_argument("--max-depth", type=none_or(int), default=defaults["max_depth"])
    parser.add_argument("--learning-rate", type=float, default=defaults["learning_rate"])
    parser.add_argument("--random-state", type=int, default=defaults["random_state"])
    return parser.parse_args()


def build_model(cfg: DatasetConfig, model_type: str, hyperparams: dict, seed: int) -> Pipeline:
    cls = MODELS[model_type]
    extra = {"random_state": seed} if model_type != "dummy" else {"strategy": "prior"}
    if model_type == "logistic_regression":
        extra["max_iter"] = 500
    if model_type == "random_forest":
        extra["n_jobs"] = 1
    return Pipeline(
        [("preprocess", cfg.build_preprocessor()), ("model", cls(**hyperparams, **extra))]
    )


def decision_threshold(cfg: DatasetConfig, class_weight, y_train: pd.Series) -> float:
    k = (y_train == 0).sum() / (y_train == 1).sum() if class_weight == "balanced" else 1.0
    return cfg.cost_threshold(float(k))


def compute_metrics(cfg: DatasetConfig, y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    fn = int(((y_true == 1) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    business_cost = float(fn * cfg.cost_false_negative + fp * cfg.cost_false_positive)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "business_cost": business_cost,
    }


def raw_data_md5() -> str:
    if Path("dvc.lock").exists():
        lock = yaml.safe_load(Path("dvc.lock").read_text(encoding="utf-8"))
        for out in lock.get("stages", {}).get("download", {}).get("outs", []):
            if "md5" in out:
                return out["md5"]
    cfg = load_config()
    return hashlib.md5(Path(cfg.raw_path).read_bytes()).hexdigest()


def main() -> None:
    args = parse_args()
    cfg = load_config()

    X_train, y_train = cfg.read_xy(TRAIN_CSV)
    X_test, y_test = cfg.read_xy(TEST_CSV)
    if len(X_train) > 12000:
        X_train, y_train = X_train.iloc[:12000], y_train.iloc[:12000]
    if len(X_test) > 3000:
        X_test, y_test = X_test.iloc[:3000], y_test.iloc[:3000]

    hyperparams = {k: getattr(args, k) for k in MODEL_PARAMS[args.model]}
    hp_str = "-".join(f"{k}={v}" for k, v in hyperparams.items())
    run_name = f"{args.model}-{hp_str}" if hp_str else args.model

    threshold = decision_threshold(cfg, hyperparams.get("class_weight"), y_train)
    launched_by = os.environ.get("LAUNCHED_BY") or (
        "dvc" if os.environ.get("DVC_STAGE") else "manual"
    )

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        model = build_model(cfg, args.model, hyperparams, args.random_state)
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(cfg, y_test, proba, threshold)

        mlflow.log_params(
            {
                "model": args.model,
                "random_state": args.random_state,
                "decision_threshold": round(threshold, 6),
                **{k: str(v) for k, v in hyperparams.items()},
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "model_type": args.model,
                "dataset": cfg.name,
                "data_md5": raw_data_md5(),
                "launched_by": launched_by,
            }
        )

        signature = infer_signature(X_train.head(5), model.predict_proba(X_train.head(5)))
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            pip_requirements=PIP_REQUIREMENTS,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            metadata={"decision_threshold": threshold},
        )

        shutil.rmtree(MODEL_DIR, ignore_errors=True)
        mlflow.sklearn.save_model(
            model,
            MODEL_DIR,
            signature=signature,
            pip_requirements=PIP_REQUIREMENTS,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            metadata={"mlflow_run_id": run.info.run_id, "decision_threshold": threshold},
        )

        summary = ", ".join(f"{k}={v:.3f}" for k, v in metrics.items() if k != "business_cost")
        cost = metrics["business_cost"]
        print(f"{run_name}: seuil={threshold:.3f}, {summary}, business_cost={cost:.0f}")
        print(f"run_id : {run.info.run_id}")
    gc.collect()


if __name__ == "__main__":
    main()


def file_md5(path: str | Path) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
