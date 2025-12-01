# Dockerfile — builds model during image build (recommended)
FROM python:3.11-slim

WORKDIR /app

# Install system deps for pip if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code needed to build the model and run the server
COPY save_model.py .
COPY app ./app

# Run the model training script which will create models/pipeline_artifact.joblib
# save_model.py should write to ./models/pipeline_artifact.joblib
RUN python save_model.py

# Expose port and run uvicorn
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]


