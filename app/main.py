"""Web app and API that serve the champion model."""
import uuid
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import (ALIAS, DATA_DIR, FEATURES, LOG_FILE, MODEL_NAME, REPORTS_DIR,
                        TRACKING_URI)
from src.explain import Explainer
from src.features import build_features, missing_skills

app = FastAPI(title="Explainable Internship Recommender")
_cache = {}


class Student(BaseModel):
    skills: str = Field(examples=["python;sql;pandas"])
    cgpa: float = Field(ge=0, le=10)
    projects: int = Field(ge=0, le=50)
    past_internships: int = Field(ge=0, le=20)
    certifications: int = Field(ge=0, le=50)
    interest: str
    location: str


def load():
    """Loads the model once. Restart the app to pick up a newly promoted model."""
    if not _cache:
        try:
            mlflow.set_tracking_uri(TRACKING_URI)
            client = mlflow.MlflowClient()
            version = client.get_model_version_by_alias(MODEL_NAME, ALIAS).version
            model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
            reference = pd.read_csv(REPORTS_DIR / "reference_features.csv")
            internships = pd.read_csv(DATA_DIR / "internships.csv")
        except Exception as error:
            raise HTTPException(503, f"Model not ready. Run the pipeline first. ({error})")
        _cache.update(model=model, version=str(version), internships=internships,
                      explainer=Explainer(model, reference))
    return _cache


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": load()["version"]}


@app.post("/recommend")
def recommend(student: Student, top_k: int = 5):
    cache = load()
    profile = student.model_dump()
    jobs = cache["internships"].to_dict("records")
    rows = pd.DataFrame([build_features(profile, j) for j in jobs])[FEATURES].astype(float)

    LOG_FILE.parent.mkdir(exist_ok=True)  # used later for drift monitoring
    rows.assign(request_id=uuid.uuid4().hex).to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)

    prob = cache["model"].predict_proba(rows)[:, 1]
    top = prob.argsort()[::-1][: max(1, min(top_k, 10))]
    reasons = cache["explainer"].explain(rows.iloc[top])
    return {
        "model_version": cache["version"],
        "recommendations": [
            {"title": jobs[i]["title"], "company": jobs[i]["company"],
             "location": jobs[i]["location"], "score": round(float(prob[i]) * 100, 1),
             "missing_skills": missing_skills(profile, jobs[i]), "reasons": why}
            for i, why in zip(top, reasons)
        ],
    }
