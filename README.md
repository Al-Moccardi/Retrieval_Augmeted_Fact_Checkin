## Multi-Agent Fact Checking (v13)

Backend + frontend stack for document ingestion, retrieval-assisted fact-checking, qualitative assessments, and report export.

## Repository layout

- `backend/`: FastAPI application and core pipelines (ingest, retrieval, fact-checking, reporting).
- `frontend/`: Streamlit UI.
- `backend/tests/`: unit + integration tests.
- `bruno/Netwice/requests/`: Bruno API collection for manual and E2E API testing.
- `data/`: runtime data (questionnaires, uploaded docs, branding).
- `audit/`: SQLite DB and audit artifacts.

## Requirements

- Python **3.11**
- Docker + Docker Compose (recommended)
- Optional local tools for quality gates:
  - `ruff`
  - `isort`
  - `mypy`

Install Python dependencies (local mode):

```bash
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

## Run with Docker Compose (recommended)

Start backend + frontend:

```bash
docker compose up --build backend frontend
```

Access:

- Backend API: `http://localhost:8000`
- Frontend: `http://localhost:8501`

Optional Ollama profile:

```bash
docker compose --profile docker_ollama up --build
```

## Run locally (without Docker)

### 1) Start backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### 2) Start frontend

```bash
streamlit run frontend/app/Home.py --server.port=8501 --server.address=0.0.0.0
```

## Question source configuration

Question seeding now prefers the following files in order:

1. `data/questionnaire_all_classes_point_of_alert.json`
2. `data/questionnaire_default.json`

If the first exists, it is used automatically during bootstrap/seeding.

## Test suite (before spinning containers)

### One-shot preflight

Use this script to run all essential checks in sequence:

```bash
bash scripts_backend_preflight.sh
```

It runs:

1. `python -m unittest discover -s backend/tests -v`
2. `python -m compileall backend frontend`
3. `ruff check backend/tests backend/core/auth.py backend/core/observability.py backend/core/api`
4. `isort --check-only backend/tests backend/core/auth.py backend/core/observability.py backend/core/api/schemas.py`
5. `mypy backend/core/auth.py backend/core/observability.py backend/core/api/schemas.py --ignore-missing-imports`

### Run tests only

```bash
python -m unittest discover -s backend/tests -v
```

### Run integration lifecycle test only

```bash
python -m unittest backend.tests.test_api_lifecycle_integration -v
```

### Compile checks only

```bash
python -m compileall backend frontend
```

## API manual testing with Bruno

1. Open Bruno.
2. Load collection from `bruno/Netwice/requests/`.
3. Suggested core flow:
   - `02_create_case`
   - `03_upload_document`
   - `04b_ingest_fast` (or `04_ingest`)
   - `05b_factcheck_start_fast_mode` (or `05_factcheck_start`)
   - `06_factcheck_job_status`
   - `07_factcheck_job_result`
   - `13_generate_pdf`
   - `16_export_case_zip`

## CI gates

CI workflow is in `.github/workflows/ci.yml` and enforces tests + quality checks on push/PR.

## Troubleshooting

### PDF timeout from frontend (`ReadTimeout`)

If PDF generation takes too long:

- ensure fact-check job completed before requesting PDF,
- reduce job load using `fast_mode: true`,
- verify backend is healthy and not CPU-bound,
- inspect backend logs for request latency and errors.

### Generic answers despite evidence

The fact-check pipeline includes extractive fallback responses when LLM output is empty. If you still see low-value answers:

- verify ingestion completed successfully,
- verify relevant docs/pages are present in retrieval contexts,
- run the integration tests to confirm pipeline behavior.