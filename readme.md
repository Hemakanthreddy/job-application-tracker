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
- Search by company, role or notes; filter by status; sort and paginate. The web page has a search box, status filter and sort menu, and the summary cards always show totals for all applications.
- Statistics endpoint with per-status counts, response rate and offer rate.
- Health-check endpoint that verifies the database connection.
- **AI assistant** (see below): auto-fill from a job posting, email status suggestions, resume match, message drafts.
- REST API documentation through Swagger UI.
- CI with linting, 278 automated tests, and dependency checks.
- **AI quality gate:** an evaluation suite that fails the build if AI accuracy drops (see below).

## AI Assistant

The AI features give **suggestions only**. Nothing is saved or changed until you review it and press Save.

| Feature | Endpoint | What it does |
|---|---|---|
| Job posting extraction | `POST /ai/extract-job` | Finds company, role, location, skills, level and link in pasted text. The web page uses it to auto-fill the form. |
| Email analysis | `POST /ai/parse-email` | Suggests a status (Interview, Assessment, Offer, Rejected) with confidence, the phrases behind it, and any dates mentioned. |
| Resume match | `POST /ai/match-resume` | Compares resume text with a job description: match percentage, matched and missing skills, suggestions. The resume is not stored. |
| Message drafts | `POST /ai/draft` | Writes an editable cover letter, follow-up, or recruiter message in a formal, friendly or concise tone. |
| Usage | `GET /ai/usage` | Call counts, cache and failure rates, live-call latency (average, p95, max), tokens, and breakdowns by task and engine. Input text is never logged. Page: `/monitoring`. |

On the web page the assistant is a collapsed panel at the bottom (open it from the **AI Assistant** link in the sidebar), so the main dashboard stays as it was. It has a panel for each feature: job posting auto-fill, email status suggestions, resume match, and message drafts. Drafts open in an editable box with a copy button, and can fall back to the company and role in the form below.

### Important: what powers it today

The built-in provider is called `mock`. It is a **rule-based engine** (keyword and pattern matching), not a language model. It is free, needs no API key, and gives the same answer every time, which makes the whole pipeline testable. It is less capable than a real model: it only knows a fixed list of skills, and the resume match is a keyword estimate that does not judge the quality of your experience.

### Chat assistant (floating chat box)

A round chat button sits in the bottom-right corner of the page (it floats above the page, so the dashboard layout is unchanged). Click it to ask questions in plain English. Replies show typing dots for about a second and are then written out word by word (skipped automatically for people whose system is set to reduce motion):

- About your own applications: "How many interviews do I have?", "Which ones need a follow-up?", "What is the status of Acme?", "Show my latest application", "What is my response rate?"
- About the tracker: "How do I add an application?", "How do I filter by status?", "How does resume match work?"

The chat is **read-only**: it never adds, edits or deletes anything. Only company, role, status and dates are given to the AI engine (never notes or links), and at most your 40 newest applications are listed (counts always cover all of them). Replies are shown as plain text, never as HTML. The window header says which engine answers: the built-in rule-based engine (works with no setup, handles the questions above) or, with `AI_PROVIDER=ollama`, the real model, which understands more free-form questions. If Ollama is off, the chat shows the same clear error as the other AI features.

API: `POST /ai/chat` with `{"message": "...", "history": [...]}` (up to 6 earlier turns). It is covered by tests and by 16 cases in the AI evaluation (`evals/datasets/chat.json`). The rule-based engine knows a fixed set of questions; two of those cases (open-ended questions such as "What should I do next?") are known misses that a real model should handle.

### AI monitoring page (LLMOps)

Open `http://localhost:8000/monitoring` (or the link at the bottom of the AI Assistant panel) to see how the AI features are being used: total calls, cache hit rate, failure rate, average and slowest-5% (p95) latency, tokens used, a breakdown by task and by AI engine, and the most recent calls. It refreshes every 5 seconds. The same numbers are available as JSON at `GET /ai/usage`.

Latency figures cover only *live* calls (answered by the AI engine, not from the cache and not failed), because cached answers take about 0 ms and would make a slow model look fast. Tokens are the model's own counts when it reports them (Ollama does), otherwise a rough estimate.

Limits: the numbers live in memory, cover the last 500 calls and reset when the server restarts. The text you send is never recorded.

### Email status model (MLOps)

`ml/` holds a small machine-learning model that reads a recruiter email and predicts whether it means **Interview, Assessment, Offer, Rejected or Other** (no status change). It is trained with scikit-learn (TF-IDF word pairs + logistic regression) and the app **uses it** to suggest a status when you paste an email (rule-based engine only), and every training run can be **tracked with MLflow**. Retraining is checked automatically in GitHub Actions.

```bash
pip install -r requirements-dev.txt     # scikit-learn is a dev-only dependency
python -m ml.train                      # retrain, rewrite models/email_status/
python -m ml.data.build_train_data      # regenerate the synthetic training data
python -m ml.train --track              # train and record the run in MLflow
python -m ml.compare                    # table of all recorded runs, best marked
```

What is in the repository:

| Path | What it is |
|---|---|
| `ml/data/train.jsonl` | 450 **synthetic** emails, generated from templates with a fixed seed. Many deliberately contain misleading words (a rejection that says "offer"). |
| `ml/data/test.jsonl` | 50 **hand-written** emails with different wording, never used for training or for any choice. |
| `ml/train.py` | Picks the regularisation on a validation split made of whole groups of emails the model did not see, trains the final model, scores it, and writes the files below. |
| `models/email_status/model.json` | The trained model as plain JSON (vocabulary + weights). No pickle file, so loading cannot run code, and the app can use it **without scikit-learn or numpy** (`ml/model.py`). |
| `models/email_status/metadata.json` | Version, training time, settings, SHA-256 hashes of the data and model files, library versions, all metrics and the known limitations. |

Results on the 50 hand-written test emails (the model that is committed): **88% accuracy, 88% macro F1**; the existing rule-based engine gets 42% on the same emails. Read that comparison carefully: the rules only know a fixed list of phrases and the test emails avoid them, the training templates and the test emails were written by the same person, and 50 emails is small (each one is 2 points). Expect lower accuracy on real inbox emails. Replace the synthetic data with real labeled emails to get a trustworthy number.

Tests check that the JSON model gives the same probabilities as scikit-learn, that the committed model meets a minimum score, that retraining is reproducible, and that the metadata hashes still match the data files (so editing the data without retraining fails CI).

**How the app uses the model** (`app/ai/email_model.py`): the model decides `suggested_status` and `confidence` (75%+ sure is "high", 50%+ "medium", otherwise "low"; "Other" means no status change). Dates and the summary still come from the rules. Before use, the file's SHA-256 is checked against `metadata.json`. If the file is missing, edited, unreadable, or the model is under 40% sure, the app uses the rules instead, so nothing breaks. `GET /ai/status` shows whether the model is active and which version. Switch it off with `EMAIL_MODEL=off` in `.env`; `EMAIL_MODEL_DIR` points to another model folder. With `AI_PROVIDER=ollama` the language model reads the email and this classifier is not used.

On the 14-email evaluation suite the status accuracy goes from 86% (rules) to 100% (model). Treat the 100% with care: some training templates were written while looking at those emails, so it is not an independent test. The 88% on the hand-written test set above is the better estimate, and still optimistic.

**Run tracking (MLflow):** `--track` stores each run's settings (C, seed, data fingerprints, example counts), results (accuracy, macro F1, per-class F1, the rule-based baseline) and the model files in a local SQLite file `mlflow.db` plus `mlruns/` (neither is committed). `python -m ml.compare` prints the runs side by side. To browse them in a browser: `pip install mlflow` then `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Only the light `mlflow-skinny` package (plus `alembic`, which its SQLite store needs) is in `requirements-dev.txt`, and MLflow's usage reporting is switched off.

**Automatic retraining (GitHub Actions, `retrain-model.yml`):** when `ml/` or `models/` change in a pull request, or the data or `ml/train.py` change on `main`, or you start it by hand, the workflow trains a candidate model and compares it with the one committed in `models/email_status` (`ml/promote.py`). The candidate is promoted only if its **macro F1 is at least one point higher and its accuracy is not lower**. The run summary shows both models in a table, and the artifacts hold the files:

| Artifact | Contents |
|---|---|
| `email-model-candidate` | the newly trained model, always |
| `email-model-decision` | `decision.json` with the numbers and the reason |
| `email-model-promoted` | the same model, **only when it beat the current one** |

The workflow never pushes to the repository. If a model is promoted, download the artifact, copy `model.json` and `metadata.json` into `models/email_status/` and commit them (or run `python -m ml.promote --apply` locally). Two things to know. First, if you change the data, the existing test that checks the data hashes fails until a model trained on that data is committed; if the new model is not better, you decide whether to accept it anyway. Second, the comparison uses the same 50 hand-written test emails every time, so many promotions will slowly fit the model to them; add a fresh test set once you have real labelled emails.

### Quality, speed and cost gate in CI (LLMOps)

The **AI Evaluation** GitHub Action runs on every change to the AI code, evaluation data or workflow, and every Monday. It fails the build when:

- a quality score falls below `evals/thresholds.json`, **or**
- speed or token use goes over `evals/budgets.json` (average and p95 latency, average input and output tokens per call, and input tokens per call for each task). Budgets are set per engine kind, because a local model is far slower than rules. The limits for "language model" are starting guesses; adjust them after your first real run. A prompt that suddenly becomes much longer is caught here before it makes every call slower and more expensive.

It also compares the scores with the latest successful run on `main` and shows the change, with a warning when a score falls by 2 points or more. That comparison is **information only** and never fails the build, because adding harder test cases can lower scores on purpose. On pull requests from this repository, the table is posted as a comment (updated on each push) and also shown on the run summary page; the full JSON report is kept as a build artifact for 30 days. There is no long-term chart: history is the comparison with `main` plus those artifacts.

Run the same checks locally:

```bash
python -m evals.run_eval                          # scores + budgets
python -m evals.run_eval --out report.json        # save a report
python -m evals.run_eval --baseline report.json   # compare with an earlier report
```

### Feedback on chat replies (LLMOps)

Under each chat reply there is a **Helpful / Not helpful** button. Feedback is saved only when you click, as one line per rating in `data/ai_feedback.jsonl` (folder not committed to git; change it with `AI_FEEDBACK_FILE`). Each line holds the question, the reply, the rating, the engine and prompt version. It never holds your saved applications. The monitoring page shows the share of helpful replies.

Turn bad replies into new tests:

```bash
python -m evals.feedback_to_cases
```

This writes `data/chat_candidates.json` with one candidate per distinct "not helpful" question (questions already in the dataset are skipped). Write what a good reply should mention in `contains` / `excludes`, then move the case into `evals/datasets/chat.json`. Candidates are never used by the quality gate until a person reviews them, so unreviewed feedback cannot change the scores.

API: `POST /ai/feedback` and `GET /ai/feedback/summary`.

### Use a real language model (Ollama, free, on your own PC)

By default the assistant uses the rule-based engine above. You can switch to a real language model running **on your own computer** with [Ollama](https://ollama.com). It is free, needs no API key, and the text you paste never leaves your machine.

1. Install Ollama and start it.
2. Download a model once: `ollama pull llama3.2`
3. Add to your local `.env` (see `.env.example`):

   ```env
   AI_PROVIDER=ollama
   OLLAMA_MODEL=llama3.2
   ```

4. Restart the app and open `http://localhost:8000/ai/status?check=true`. It should say Ollama is running and the model is ready. The AI panel on the page then says which model it uses.

Optional settings: `OLLAMA_BASE_URL` (default `http://localhost:11434`) and `OLLAMA_TIMEOUT` (seconds, default 120; the first answer is slow while the model loads).

If Ollama is not running, the model is missing or it takes too long, the AI panel shows a clear error (for example "Could not connect to Ollama... Is Ollama running?") instead of quietly switching to the rule-based engine. Set `AI_PROVIDER=mock` to go back.

To measure how a model does on the evaluation datasets without failing on the thresholds:

```bash
python -m evals.run_eval --report-only
```

A real run makes 32 model calls and can take several minutes on a CPU.

**Be honest about quality:** small local models are less predictable than hosted ones. The Ollama integration is tested against a simulated Ollama server in the automated tests (CI never needs Ollama), but the prompts were first written for the rule-based engine and may need tuning for your model. Use the evaluation scores to decide, not a feeling.

### How the AI pipeline is built

- **Provider-neutral:** the app talks to an `LLMProvider` interface (`app/ai/providers.py`). A real model can be added by writing one class and calling `register_provider(...)`, then setting `AI_PROVIDER`. No other code changes.
- **Versioned prompts:** prompts live in `app/ai/prompts/` as files such as `extract_job_v1.txt`. Every response and usage event records the prompt version. The mock provider does not read these files (it uses fixed rules); they are what a real model provider would receive.
- **Output validation:** every model answer must match a Pydantic schema. Invalid output is retried once, then returns a clear `502` error. Failed answers are never cached.
- **Caching:** identical requests are served from an in-memory cache, separately per provider.
- **Usage tracking:** latency, token estimates, cache hits and failures are recorded without storing the text sent.
- **Input limits:** text fields have minimum and maximum lengths. Prompts tell the model to treat pasted text as data, not instructions.
- **Privacy:** pasted text is not stored by this app. With `mock` or Ollama it stays on your computer. If you later connect an external hosted model, the text you paste will be sent to that provider.

Current limits: the cache and usage log live in memory and reset when the server restarts.

## AI Quality Evaluation (LLMOps)

A change to the AI rules or prompts can quietly make answers worse. The evaluation suite catches that.

- **Datasets:** `evals/datasets/` holds 32 hand-written cases (12 job postings, 14 recruiter emails, 6 resume matches) with the expected answers.
- **Scoring:** `python -m evals.run_eval` runs every case through the real pipeline and scores it: per-field accuracy and skill F1 for job extraction, status and date accuracy for emails, and match-percent and missing-skill accuracy for resume matching.
- **Quality gate:** scores are compared with the minimums in `evals/thresholds.json`. If any score is lower, the command exits with an error and the `AI Evaluation` GitHub Actions workflow fails.
- **Traceability:** each report records the prompt version used.
- **In GitHub Actions:** the workflow runs on changes to `app/ai/` or `evals/`, every Monday, and on demand. Results appear on the run summary page and the full report is uploaded as an artifact.

Current scores for the built-in rule-based engine (run `python -m evals.run_eval` to reproduce):

| Task | Key scores |
|---|---|
| Job extraction | company 92%, role 92%, location 92%, experience level 100%, skills F1 96% |
| Email analysis | status 86%, dates 100% |
| Resume match | match percent 100%, missing skills 100% |

**Read these honestly.** The datasets are small and written by the project author, and some cases were chosen because the rule-based engine is known to fail them (for example, a job post written as prose instead of labelled lines, a polite rejection with no usual keywords, and skills outside the fixed list). The scores show that the current rules did not get worse. They do not measure accuracy on real emails or postings.

The weekly run is more useful once a real model is connected, because a real model can change behaviour without any change to this repository.

## Project Structure

```text
job-application-tracker/
│
├── .github/workflows/
│   ├── ci.yml                  # lint, tests, dependency check
│   └── ai-evals.yml            # AI quality gate
│
├── app/
│   ├── ai/
│   │   ├── prompts/            # versioned prompt files
│   │   ├── heuristics.py       # rule-based logic for the mock provider
│   │   ├── prompts.py          # prompt loading and versions
│   │   ├── feedback.py         # thumbs up/down storage
│   │   ├── chat.py             # chat context and rule-based chat replies
│   │   ├── providers.py        # provider interface, mock + Ollama providers, registry
│   │   ├── router.py           # /ai endpoints
│   │   ├── schemas.py          # AI request and response models
│   │   └── service.py          # validation, retry, cache, usage log
│   ├── database.py
│   ├── main.py
│   ├── models.py
│   └── schemas.py
│
├── evals/
│   ├── datasets/               # expected answers for each AI task
│   ├── run_eval.py             # scoring and quality gate
│   └── thresholds.json         # minimum acceptable scores
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── tests/
│   ├── conftest.py
│   ├── test_applications.py
│   ├── test_ai.py
│   ├── test_evals.py
│   ├── test_ollama.py
│   ├── test_chat.py
│   ├── test_monitoring.py
│   ├── test_feedback.py
│   ├── test_eval_gate.py
│   ├── test_ml.py
│   └── test_frontend.py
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
    FastAPI Backend ----> AI service ----> Provider (mock or Ollama)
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

A second workflow, `AI Evaluation` (`.github/workflows/ai-evals.yml`), scores the AI features and fails if quality drops. It runs when `app/ai/` or `evals/` change, weekly on Mondays, and on demand.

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

Optional: set `AI_PROVIDER=mock` (the default, rule-based) or `AI_PROVIDER=ollama` to choose the AI engine. See "Use a real language model" above.

### 4. Start the application

```bash
uvicorn app.main:app --reload
```

## Running the Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
python -m evals.run_eval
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
- Automate linting, testing and AI quality evaluation with GitHub Actions.
- Learn how to build AI features with validation, versioned prompts, caching and usage tracking.

## Future Improvements

- Connect a real language model by registering a provider.
- Grow the evaluation datasets with real (anonymised) examples.
- Browser-based end-to-end tests for the frontend.
- Follow-up dates and database migrations.
- Cloud deployment.

## Author

**Hemakanth Reddy**

B.Tech – Electronics and Communication Engineering

GitHub: [Hemakanthreddy](https://github.com/Hemakanthreddy)

---

If you find this project useful, consider giving it a star!
