"""Runs the whole ML pipeline with one command: python pipeline.py"""
from src.data import ingest
from src.train import make_dataset, train_and_register
from src.validate import validate


def main():
    print("[1/5] Ingesting data")
    students, internships, applications = ingest()
    print("[2/5] Validating data")
    validate(students, internships, applications)
    print("[3/5] Building features")
    data = make_dataset(students, internships, applications)
    print("[4/5] Training models (tracked in MLflow)")
    report = train_and_register(data)
    print("[5/5] Quality gate and registry")
    print(f"  best = {report['best_model']}, test ROC-AUC = {report['test']['roc_auc']:.3f}")
    print(f"  version {report['version']} "
          + ("PROMOTED to champion" if report["promoted"] else "NOT promoted"))


if __name__ == "__main__":
    main()
