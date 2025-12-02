# app/Dockerfile - FastAPI backend
FROM python:3.11-slim

WORKDIR /app

# copy only requirements then install (cache)
COPY ../requirements.txt /app/requirements.txt
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r /app/requirements.txt

# copy app code
COPY . /app

# make models available inside container - you can COPY or mount at runtime
# If you prefer to COPY the artifact at build-time (not recommended for frequent updates):
# COPY ../models /models
ENV ARTIFACT_PATH="/models/pipeline_artifact.joblib"

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
