# MLOps Pipeline for an Explainable Internship Recommendation System

A student enters their profile; the system ranks internships, shows **why** each got
its score, and lists the skills to learn. The focus of the project is **MLOps**:
automating how the model is built, tracked, released and watched.

## 1. Run it

**With Docker** (Docker Desktop must be running):

    docker compose up --build

- Web app: http://localhost:8000
- MLflow dashboard: http://localhost:5000
- API docs: http://localhost:8000/docs

**Without Docker** (Python 3.12 or newer), in the VS Code terminal:

    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python pipeline.py
    uvicorn app.main:app --port 8000

MLflow dashboard without Docker (second terminal):

    mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000

## 2. What is MLOps?

DevOps is for shipping code. MLOps is for shipping **models**. A model depends on
code AND data, and it gets worse when real-world data changes. So we need to
automate training, record every experiment, control which model is live, and monitor it.

## 3. Architecture

    CSV data -> validate -> features -> train 3 models -> quality gate -> model registry
                                             |                                |
                                       MLflow tracking                        v
                        retrain <- drift monitor <- request logs <- FastAPI web app + SHAP

## 4. Each MLOps part, in simple words

| Concept | File | What to say |
|---|---|---|
| Pipeline | pipeline.py | One command runs every step in a fixed order, so results are repeatable. |
| Data ingestion | src/data.py | Loads students, internships and past applications. |
| Data validation | src/validate.py | Bad data stops the pipeline before it can create a bad model. |
| Feature engineering | src/features.py | Converts a student and internship pair into 8 numbers. Training and app share this code. |
| Experiment tracking | src/train.py | MLflow records parameters, metrics and the model for every run. |
| Model registry | src/train.py | Every trained winner gets a version number. The alias "champion" marks the live one. |
| Quality gate | src/train.py | Promote only if test ROC-AUC >= 0.70 and not clearly worse than the current champion. |
| Explainability | src/explain.py | SHAP shows how many points each feature added or removed. |
| Serving | app/main.py | FastAPI loads the champion from the registry and answers requests. |
| Monitoring | src/monitor.py | PSI compares live data with training data to detect drift. |
| Containers | Dockerfile, docker-compose.yml | Same environment on every computer. |
| CI/CD | .github/workflows/ci.yml | On each push to GitHub: test, train, build the image. |

**Docker image vs container:** an image is the packaged recipe (code, Python,
libraries). A container is a running copy of it. We build ONE image and start three
containers from it: `mlflow` (server), `trainer` (runs the pipeline and exits),
`api` (web app).

## 5. The models and the metric

Logistic regression, random forest and gradient boosting are compared. Data is split
60% train, 20% validation, 20% test, keeping each student in only one part. The winner
is picked on validation data; the test data is used to report the result and run the gate.

**ROC-AUC**: take one shortlisted and one rejected application at random. It is the
chance the model scores the shortlisted one higher. 0.5 is guessing, 1.0 is perfect.
On the included data: about 0.82, with logistic regression winning.

## 6. Reading the explanation

"Skill match = 1.0: +43 points" means this student's skill match raised the score by
43 percentage points compared with an average application. The starting average plus
all the points equals the final score.

## 7. Demo script for your guides (about 5 minutes)

1. `docker compose up --build` (build it once beforehand; the first build is slow).
2. Open port 5000: show the three runs, compare their metrics, show the registered model and `champion`.
3. Open port 8000: enter a profile, show the ranking, reasons and missing skills.
4. Remove some skills and submit again: the score and reasons change.
5. Drift demo: `docker compose run --rm api python -m src.monitor --simulate`
6. Retrain: `docker compose run --rm trainer`, then show the new version in MLflow.
7. `docker compose restart api` so the app loads the new champion.
8. `docker images` and `docker ps` to show the image and containers.

## 8. Likely viva questions

**Why MLflow?** To compare experiments and know exactly which model is live and how it was made.

**Why did the simplest model win?** The labels were generated from a mostly linear rule, so logistic regression fits it well.

**Is your data real?** No. It is synthetic, so the accuracy shows that the pipeline works, not that it predicts real hiring.

**What is training-serving skew?** Features computed differently in training and in the app. We avoid it with one shared function.

**What is data drift?** Live inputs no longer look like training data, for example students' CGPA or skills change.

**Is retraining automatic?** No. The monitor raises the alert and a person runs the pipeline with new labelled data.

**How do you roll back?** Move the `champion` alias to an older version and restart the app.

**Why SHAP?** It splits one prediction fairly among the features and works with any of the three models.

**Limitations:** synthetic data, no login, no scheduled retraining, and fairness/bias is not tested.

## 9. Using real data

Replace the files in `data/` keeping the same column names, then run the pipeline again.

## Team and roles

- **Tejaswini K** (`T-9535`): Built the initial MLOps pipeline (data ingestion, validation, feature engineering, MLflow experiment tracking and model registry, SHAP explainability, FastAPI app, drift monitoring, Docker setup, CI workflow, and initial tests) and merged PR #1.
- **Vandana K** (`Vandanak12`): Added the duplicate student ID validation test (`test_duplicate_student_id_is_rejected`) and documented team roles in the README.
