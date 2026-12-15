# Job Application Tracker

A web-based Job Application Tracking System built using **Python, FastAPI, and PostgreSQL**.

The application helps users manage job applications through REST APIs and a simple web interface. It includes an **AI assistant** that turns pasted job postings and recruiter emails into form suggestions, and a **GitHub Actions CI workflow** that lints the code and runs the automated tests on every push and pull request.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| FastAPI | REST API development |
| PostgreSQL | Relational database |
| SQLAlchemy | Database interaction |
| Pydantic | Request and AI-output validation |
| HTML / CSS / JavaScript | Frontend |
| pytest | Automated testing (in-memory SQLite) |
| Ruff | Linting |
| Git & GitHub | Version control |
| GitHub Actions | CI automation |

## Features

- Create, view, update (full and partial), and delete job applications.
- Track application status: Applied, Interview, Assessment, Offer, and Rejected.
- Search by company, role or notes; filter by status; sort and paginate.
- Statistics endpoint with per-status counts, response rate and offer rate.
- Health-check endpoint that verifies the database connection.
- **AI assistant** (see below): auto-fill from a job posting, email status suggestions, resume match, message drafts.
- REST API documentation through Swagger UI.
- CI with linting, 59 automated tests, and dependency checks.

## AI Assistant

The AI features give **suggestions only**. Nothing is saved or changed until you review it and press Save.

| Feature | Endpoint | What it does |
|---|---|---|
| Job posting extraction | `POST /ai/extract-job` | Finds company, role, location, skills, level and link in pasted text. The web page uses it to auto-fill the form. |
| Email analysis | `POST /ai/parse-email` | Suggests a status (Interview, Assessment, Offer, Rejected) with confidence, the phrases behind it, and any dates mentioned. |
| Resume match | `POST /ai/match-resume` | Compares resume text with a job description: match percentage, matched and missing skills, suggestions. The resume is not stored. |
| Message drafts | `POST /ai/draft` | Writes an editable cover letter, follow-up, or recruiter message in a formal, friendly or concise tone. |
| Usage | `GET /ai/usage` | Call counts, cache hits, failures, average latency and token estimates. Input text is never logged. |

The web page has panels for job extraction and email analysis. Resume match and drafts are available through the API at `/docs`.

### Important: what powers it today

The built-in provider is called `mock`. It is a **rule-based engine** (keyword and pattern matching), not a language model. It is free, needs no API key, and gives the same answer every time, which makes the whole pipeline testable. It is less capable than a real model: it only knows a fixed list of skills, and the resume match is a keyword estimate that does not judge the quality of your experience.

### How the AI pipeline is built

- **Provider-neutral:** the app talks to an `LLMProvider` interface (`app/ai/providers.py`). A real model can be added by writing one class and calling `register_provider(...)`, then setting `AI_PROVIDER`. No other code changes.
- **Versioned prompts:** prompts live in `app/ai/prompts/` as files such as `extract_job_v1.txt`. Every response and usage event records the prompt version. The mock provider does not read these files (it uses fixed rules); they are what a real model provider would receive.
- **Output validation:** every model answer must match a Pydantic schema. Invalid output is retried once, then returns a clear `502` error. Failed answers are never cached.
- **Caching:** identical requests are served from an in-memory cache, separately per provider.
- **Usage tracking:** latency, token estimates, cache hits and failures are recorded without storing the text sent.
- **Input limits:** text fields have minimum and maximum lengths. Prompts tell the model to treat pasted text as data, not instructions.
- **Privacy:** pasted text is not stored by this app. If you later connect an external model, the text you paste will be sent to that provider.

Current limits: the cache and usage log live in memory and reset when the server restarts.

## Project Structure

```text
job-application-tracker/
│
├── .github/workflows/ci.yml
│
├── app/
│   ├── ai/
│   │   ├── prompts/            # versioned prompt files
│   │   ├── heuristics.py       # rule-based logic for the mock provider
│   │   ├── prompts.py          # prompt loading and versions
│   │   ├── providers.py        # provider interface, mock provider, registry
│   │   ├── router.py           # /ai endpoints
│   │   ├── schemas.py          # AI request and response models
│   │   └── service.py          # validation, retry, cache, usage log
│   ├── database.py
│   ├── main.py
│   ├── models.py
│   └── schemas.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── tests/
│   ├── conftest.py
│   ├── test_applications.py
│   └── test_ai.py
│
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── ruff.toml
└── readme.md
```

## Application Architecture

```text
       User
         |
         v
  Frontend Interface
    HTML / CSS / JS
         |
         v
    FastAPI Backend ----> AI service ----> Provider (mock today)
         |                (validation, cache, usage log)
         v
      PostgreSQL
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | API and database status (503 if the database is down) |
| POST | `/applications` | Create an application |
| GET | `/applications` | List. Query: `q`, `status`, `sort` (`newest`, `oldest`, `company`), `limit`, `offset` |
| GET | `/applications/stats` | Totals, per-status counts, response rate, offer rate |
| GET | `/applications/{id}` | Get one application |
| PUT | `/applications/{id}` | Replace all fields |
| PATCH | `/applications/{id}` | Change only the fields you send |
| DELETE | `/applications/{id}` | Delete an application |
| POST | `/ai/...` | AI assistant endpoints (see above) |

The default list order is newest applied date first.

## GitHub Actions CI Workflow

**Workflow triggers:**
- Push to the `main` branch.
- Pull requests targeting `main`.
- Manual execution using `workflow_dispatch`.

**CI pipeline steps:**

1. Checkout the repository.
2. Set up Python 3.12 with pip caching.
3. Install dependencies from `requirements-dev.txt`.
4. Validate Python syntax using `compileall`.
5. Lint with `ruff check`.
6. Run the pytest suite.
7. Check dependency consistency using `pip check`.

Superseded runs on the same branch are cancelled automatically. The tests use in-memory SQLite and never need a database or an API key.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Hemakanthreddy/job-application-tracker.git
cd job-application-tracker
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Configure PostgreSQL

Make sure PostgreSQL is installed and running.

Create a database for the application, then copy `.env.example` to `.env` and set the connection:

```env
DATABASE_URL=postgresql+psycopg://username:password@localhost:5432/job_tracker
```

Replace the example credentials with your local PostgreSQL details.

**Important:** Never commit `.env` or expose database credentials on GitHub.

Optional: set `AI_PROVIDER=mock` (the default) to choose the AI provider.

### 4. Start the application

```bash
uvicorn app.main:app --reload
```

## Running the Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
```

The test suite always uses an in-memory SQLite database. It ignores `DATABASE_URL`, so it can never touch your real data.

## Application URLs

| Service | URL |
|---|---|
| Frontend / Application | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Applications API | http://localhost:8000/applications |
| Health Check | http://localhost:8000/health |

## Project Objectives

- Build REST APIs using FastAPI.
- Understand relational database integration.
- Develop a simple frontend and backend application.
- Practice Git and GitHub version control.
- Automate linting and testing with GitHub Actions.
- Learn how to build AI features with validation, versioned prompts, caching and usage tracking.

## Future Improvements

- Connect a real language model by registering a provider.
- Evaluation dataset and CI job that checks AI output quality.
- Frontend controls for search, filters and sorting.
- Frontend panels for resume match and message drafts.
- Follow-up dates and database migrations.
- Cloud deployment.

## Author

**Hemakanth Reddy**

B.Tech – Electronics and Communication Engineering

GitHub: [Hemakanthreddy](https://github.com/Hemakanthreddy)

---

If you find this project useful, consider giving it a star!
