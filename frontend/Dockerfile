FROM python:3.11-slim
WORKDIR /app

COPY frontend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy the 'frontend' package into /app/frontend
COPY frontend /app/frontend

# IMPORTANT: for `import frontend...` to work, PYTHONPATH must include /app (the parent of /app/frontend)
ENV PYTHONPATH=/app

EXPOSE 8501
CMD ["streamlit", "run", "frontend/app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
