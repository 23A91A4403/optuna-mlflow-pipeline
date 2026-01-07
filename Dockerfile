FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/ data/

RUN mkdir -p /app/outputs

ENV MLFLOW_TRACKING_URI=file:///app/outputs/mlruns

CMD ["python", "src/optimize.py"]
