"""Stages 3 to 5: build features, train models with MLflow tracking, register the best."""
import json

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (ALIAS, EXPERIMENT, FEATURES, LABEL, MIN_ROC_AUC, MODEL_NAME,
                        REPORTS_DIR, SEED, TRACKING_URI)
from src.features import build_features

CANDIDATES = {
    "logistic_regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                            {"max_iter": 1000}),
    "random_forest": (RandomForestClassifier(n_estimators=200, max_depth=8, random_state=SEED),
                      {"n_estimators": 200, "max_depth": 8}),
    "gradient_boosting": (GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                                     random_state=SEED),
                          {"n_estimators": 100, "max_depth": 3}),
}


def make_dataset(students, internships, applications):
    s = students.set_index("student_id").to_dict("index")
    i = internships.set_index("internship_id").to_dict("index")
    rows = [build_features(s[a.student_id], i[a.internship_id])
            for a in applications.itertuples()]
    data = pd.DataFrame(rows)[FEATURES].astype(float)
    data[LABEL] = applications[LABEL].values
    data["student_id"] = applications["student_id"].values
    return data


def split(data):
    """60% train, 20% validation, 20% test. One student never appears in two parts."""
    def cut(frame, size):
        splitter = GroupShuffleSplit(n_splits=1, test_size=size, random_state=SEED)
        a, b = next(splitter.split(frame, groups=frame["student_id"]))
        return frame.iloc[a], frame.iloc[b]

    rest, test = cut(data, 0.20)
    train, val = cut(rest, 0.25)
    return train, val, test


def scores(model, frame):
    prob = model.predict_proba(frame[FEATURES])[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {"roc_auc": roc_auc_score(frame[LABEL], prob),
            "accuracy": accuracy_score(frame[LABEL], pred),
            "f1": f1_score(frame[LABEL], pred, zero_division=0)}


def champion_model():
    try:
        return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    except mlflow.exceptions.MlflowException:
        return None  # first run: nothing is registered yet


def train_and_register(data):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    train, val, test = split(data)
    REPORTS_DIR.mkdir(exist_ok=True)
    train[FEATURES].to_csv(REPORTS_DIR / "reference_features.csv", index=False)

    results = {}
    for name, (model, params) in CANDIDATES.items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(train[FEATURES], train[LABEL])
            val_scores = scores(model, val)
            mlflow.log_params({"model_type": name, **params, "train_rows": len(train)})
            mlflow.log_metrics({f"val_{k}": v for k, v in val_scores.items()})
            info = mlflow.sklearn.log_model(
                model, name="model",
                signature=infer_signature(train[FEATURES], model.predict_proba(train[FEATURES])),
                serialization_format="cloudpickle",
            )
            results[name] = {"model": model, "uri": info.model_uri, "run_id": run.info.run_id,
                             **{f"val_{k}": v for k, v in val_scores.items()}}
            print(f"  {name:20s} validation ROC-AUC = {val_scores['roc_auc']:.3f}")

    # Choose on validation data, then report once on the untouched test data.
    best = max(results, key=lambda n: results[n]["val_roc_auc"])
    test_scores = scores(results[best]["model"], test)
    with mlflow.start_run(run_id=results[best]["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})

    old = champion_model()
    old_auc = scores(old, test)["roc_auc"] if old is not None else None

    version = mlflow.register_model(results[best]["uri"], MODEL_NAME).version
    promoted = (test_scores["roc_auc"] >= MIN_ROC_AUC
                and (old_auc is None or test_scores["roc_auc"] >= old_auc - 0.005))
    if promoted:
        MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, version)

    report = {"best_model": best, "version": str(version), "promoted": promoted,
              "test": test_scores, "previous_champion_roc_auc": old_auc,
              "all_validation_roc_auc": {n: r["val_roc_auc"] for n, r in results.items()}}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    return report
