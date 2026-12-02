# Smart Server Health Diagnostics API

A lightweight FastAPI service that reads live CPU, memory and disk utilization from the local machine, classifies overall health with fixed thresholds, and asks an LLM (Groq) for a short plain-English summary and one actionable recommendation. The service never crashes on LLM problems: if the model is unavailable, misconfigured, slow or returns bad output, the endpoint still returns the real metrics and status with a deterministic fallback analysis.

## Problem Statement

Raw utilization numbers are hard to act on quickly. This API turns them into a consistent health verdict and a readable explanation, while guaranteeing that the verdict itself comes from deterministic logic rather than from the language model.

## Features

- Real-time CPU, memory and disk utilization via `psutil` (Windows and Linux).
- Configurable disk path with a platform-specific default (`C:\` on Windows, `/` elsewhere).
- Threshold classification: `HEALTHY` ≤ 70%, `WARNING` > 70% and ≤ 85%, `CRITICAL` > 85%.
- Overall status with priority `CRITICAL > WARNING > HEALTHY`.
- Groq LLM integration with a structured-JSON prompt, strict response validation and no ability for the model to change metrics or status.
- Graceful fallback for missing API key, timeouts, connection failures, rate limits, provider errors, invalid JSON and missing fields.
- Single endpoint, `GET /api/health-report`, with a stable response contract.
- Offline automated test suite (59 tests) with mocked LLM and mocked metrics where needed.

## Architecture Overview

```
HTTP request
   │
   ▼
api/routes.py ──► services/report.py  (orchestration)
                      │
        ┌─────────────┼──────────────────────┐
        ▼             ▼                      ▼
 services/metrics.py  services/status.py   services/ai_diagnostics.py
 (psutil collection)  (threshold rules)    (prompt, validation, fallback)
                                               │
                                               ▼
                                     services/llm_client.py
                                     (Groq HTTP adapter; swap providers here)
```

Configuration is centralised in `app/core/config.py`. Response models live in `app/schemas/health.py`.

Design principle: **the LLM describes, the code decides.** Status is computed before the LLM is called, and the LLM receives it as input only. Its reply is accepted only if it contains a valid `summary` and `recommendation`; any other fields are ignored.

## Technology Stack

| Area | Choice |
|---|---|
| Language | Python 3.9+ |
| Web framework | FastAPI, served by Uvicorn |
| Metrics | psutil |
| LLM access | httpx against Groq's OpenAI-compatible chat endpoint |
| Validation | Pydantic v2 |
| Config | python-dotenv, environment variables |
| Tests | pytest, FastAPI `TestClient`, `httpx.MockTransport` |

## Project Directory Structure

```
smart-server-health-api/
├── app/
│   ├── __init__.py
│   ├── main.py                 # App factory and ASGI entry point
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py           # GET /api/health-report
│   ├── services/
│   │   ├── __init__.py
│   │   ├── metrics.py          # psutil collection
│   │   ├── status.py           # Threshold classification
│   │   ├── llm_client.py       # Provider adapter (Groq)
│   │   ├── ai_diagnostics.py   # Prompt, parsing, validation, fallback
│   │   └── report.py           # Orchestration
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py           # Centralised settings
│   └── schemas/
│       ├── __init__.py
│       └── health.py           # Pydantic models
├── tests/
│   ├── __init__.py
│   ├── test_metrics.py
│   ├── test_status.py
│   ├── test_ai_diagnostics.py
│   └── test_api.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Prerequisites

- Windows 11 with PowerShell (commands below are for PowerShell)
- Python 3.9 or newer (`py --version` to check)
- A Groq API key (optional; the API works without one using fallback analysis)

## Installation

### 1. Create and activate a virtual environment

```powershell
cd smart-server-health-api
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once for your user account and retry:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `LLM_API_KEY` to your Groq key. Leave it as `your_api_key_here` or empty to run in fallback mode.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `LLM_API_KEY` | No (recommended) | none | Groq API key. Missing key triggers fallback. |
| `LLM_MODEL` | No | `llama-3.1-8b-instant` | Groq chat model name. |
| `LLM_TIMEOUT_SECONDS` | No | `10` | Seconds before the LLM call is abandoned. |
| `DISK_PATH` | No | `C:\` on Windows, `/` otherwise | Path whose disk utilization is reported. |

Never commit `.env`. It is listed in `.gitignore`.

## Running the Server

```powershell
uvicorn app.main:app --reload
```

The server starts at `http://127.0.0.1:8000`.

## Testing the Endpoint

- Browser: open `http://127.0.0.1:8000/docs` and use **Try it out** on `GET /api/health-report`.
- PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health-report | ConvertTo-Json -Depth 5
```

## API Endpoint

### `GET /api/health-report`

Collects live metrics, classifies health, requests an AI analysis and returns the report.

| Status code | Meaning |
|---|---|
| `200 OK` | Report returned. AI analysis may be a fallback; check nothing else differs. |
| `503 Service Unavailable` | Local metrics could not be read at all. Body contains a generic message. |

### Sample successful response

The shape below is what a successful Groq call produces. The values are illustrative.

```json
{
  "timestamp": "2026-12-02T12:30:00Z",
  "status": "WARNING",
  "metrics": {
    "cpu_percent": 76.5,
    "memory_percent": 68.2,
    "disk_percent": 54.0
  },
  "ai_analysis": {
    "summary": "CPU utilization is elevated at 76.5%, while memory and disk remain within normal limits.",
    "recommendation": "Check background processes consuming high CPU cycles and stop or limit the ones you do not need."
  }
}
```

### Sample fallback response

Captured from a real run of this project with no `LLM_API_KEY` set. The metrics come from the live machine and the status comes from the threshold rules.

```json
{
  "timestamp": "2026-12-02T12:28:03Z",
  "status": "HEALTHY",
  "metrics": {
    "cpu_percent": 0.0,
    "memory_percent": 6.8,
    "disk_percent": 39.7
  },
  "ai_analysis": {
    "summary": "All monitored metrics are within normal limits: CPU 0.0%, memory 6.8%, disk 39.7%.",
    "recommendation": "No immediate action is needed; continue routine monitoring."
  }
}
```

## Testing

Run the full offline suite from the project root:

```powershell
python -m pytest -v
```

The tests do not need internet access or a paid key. Metrics are mocked for deterministic results, and the LLM is replaced by a fake client or an `httpx.MockTransport`. A small number of tests read real psutil values to confirm they are numeric and in range.

Coverage areas:

- **Status classification:** threshold boundaries (70 / 70.1 / 85 / 85.1 / 86), overall priority, empty input.
- **Metrics:** rounding, numeric output, disk path handling, error mapping, platform default.
- **AI integration:** successful Groq call with correct headers and payload, missing key (no network call made), timeout, connection error, 429, HTTP 500, unexpected response shape, invalid JSON, empty reply, non-object JSON, missing or blank fields, code-fenced JSON.
- **API:** HTTP 200, exact response keys, valid UTC timestamp, real metrics passed to the LLM, LLM cannot override status, fallback keeps the same structure, API key never appears in responses, controlled 503 on metrics failure.

## Error Handling

- **Missing API key:** detected before any request. Fallback analysis is returned. No network call is attempted.
- **Timeout:** `httpx` timeout set from `LLM_TIMEOUT_SECONDS`. Mapped to a timeout error and then to fallback.
- **Connection failure:** transport errors are mapped to a connection error and then to fallback.
- **Rate limit (HTTP 429) and other HTTP errors:** mapped to provider errors and then to fallback.
- **Invalid or incomplete LLM output:** the reply must parse as a JSON object with non-blank `summary` and `recommendation` strings. Otherwise fallback is used.
- **Unexpected exceptions in the AI path:** caught, logged server-side with a traceback, and replaced by fallback.
- **Secrets:** the API key is excluded from `Settings` representation and never appears in API responses. Provider error messages sent to logs are generic.
- **Metrics failure:** the only case that does not produce a 200. It returns `503` with a generic message, because status cannot be determined without metrics.

## Technical Implementation Decisions

- **Deterministic status before AI.** The status is computed from thresholds and passed to the LLM as context. The model cannot change it, and its output is validated so that stray fields such as `"status"` are ignored.
- **Provider isolation.** `LLMClient` is a small protocol. Groq-specific details live only in `llm_client.py`. Switching to Gemini or OpenAI means writing one new class with a `complete` method.
- **Strict response contract.** `HealthReportResponse` is the single source of truth for the output shape, and fallback and LLM paths both produce it. This keeps the structure identical in every case.
- **JSON mode and code-fence tolerance.** The request asks for `json_object` output, and the parser also strips a Markdown fence if the model adds one.
- **httpx over an LLM SDK.** One HTTP call is all that is needed, so an extra SDK dependency was not justified.
- **Settings are read per request.** There are no module-level globals. Tests inject settings through FastAPI dependency overrides.
- **Blocking metrics in a sync endpoint.** `psutil.cpu_percent` samples for half a second. Using a sync route lets FastAPI run it in a worker thread, so the event loop is not blocked.

## Limitations

- The live Groq call path has been verified against a mocked provider only. Running it with a real key is a manual step described in the Testing section.
- Thresholds are fixed constants, as specified. They are not configurable via environment variables.
- Disk utilization covers a single path, not every volume.
