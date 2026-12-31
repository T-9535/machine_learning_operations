"""All settings in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
LOG_FILE = ROOT / "logs" / "requests.csv"

# Local run: a SQLite file. Docker run: the MLflow server (set by docker-compose).
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
EXPERIMENT = "internship-recommender"
MODEL_NAME = "internship_recommender"
ALIAS = "champion"  # the registry label of the model that is "in production"

MIN_ROC_AUC = 0.70  # quality gate: a weaker model is never promoted
SEED = 42

FEATURES = [
    "skill_match", "cgpa", "meets_min_cgpa", "projects",
    "past_internships", "certifications", "domain_match", "location_match",
]
LABEL = "shortlisted"
