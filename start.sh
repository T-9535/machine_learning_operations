source .venv/bin/activate
[ -f mlflow.db ] || python pipeline.py
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5001 > mlflow.log 2>&1 &
trap "kill $!" EXIT
(sleep 15; open http://localhost:8000; open http://localhost:5001) &
uvicorn app.main:app --port 8000