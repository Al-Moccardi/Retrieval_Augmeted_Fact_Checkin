FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends     ffmpeg build-essential     && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY backend /app/backend
COPY data /app/data

ENV PYTHONPATH=/app/backend
ENV ANONYMIZED_TELEMETRY=FALSE
ENV CHROMA_ANONYMIZED_TELEMETRY=FALSE

EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
