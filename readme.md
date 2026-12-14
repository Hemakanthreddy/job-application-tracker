# Job Application Tracker

A web-based Job Application Tracking System built using **Python, FastAPI, and PostgreSQL**.

The application helps users manage job applications through REST APIs and a simple web interface. It also includes a **GitHub Actions CI workflow** to automate Python code validation and dependency checks whenever changes are pushed or pull requests are created.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| FastAPI | REST API development |
| PostgreSQL | Relational database |
| SQLAlchemy | Database interaction |
| HTML | Frontend structure |
| CSS | Frontend styling |
| JavaScript | Frontend functionality |
| Git & GitHub | Version control |
| GitHub Actions | CI automation |

## Features

- Create, view, update, and delete job applications.
- Store application records in PostgreSQL.
- Track application status: Applied, Interview, Assessment, Offer, and Rejected.
- Simple frontend built with HTML, CSS, and JavaScript.
- REST API documentation through Swagger UI.
- Application health-check endpoint.
- Automated CI workflow using GitHub Actions.
- Python syntax and dependency validation.

## Project Structure

```text
job-application-tracker/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── app/
│   ├── __init__.py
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
├── .env
├── .gitignore
├── requirements.txt
└── README.md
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
    FastAPI Backend
         |
         v
      PostgreSQL
```

## GitHub Actions CI Workflow

This project uses GitHub Actions to automate basic Continuous Integration.

**Workflow triggers:**
- Push to the `main` branch.
- Pull requests targeting `main`.
- Manual execution using `workflow_dispatch`.

**CI pipeline steps:**

1. Checkout the repository.
2. Set up Python.
3. Install project dependencies.
4. Validate Python syntax using `compileall`.
5. Check dependency consistency using `pip check`.

The workflow runs on an Ubuntu GitHub-hosted runner.

This helps identify basic code and dependency issues before changes are integrated into the main branch.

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

Create a database for the application, then configure the connection in a `.env` file:

```env
DATABASE_URL=postgresql+psycopg://username:password@localhost:5432/job_tracker
```

Replace the example credentials with your local PostgreSQL details.

**Important:** Never commit `.env` or expose database credentials on GitHub.

### 4. Start the application

```bash
uvicorn app.main:app --reload
```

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
- Understand Continuous Integration fundamentals.
- Automate code and dependency validation using GitHub Actions.
- Learn how automated workflows support software development.

## Future Improvements

- Add automated application tests.
- Improve CI validation with linting.
- Explore AWS deployment.
- Introduce cloud-based database integration.

## Author

**Hemakanth Reddy**

B.Tech – Electronics and Communication Engineering

GitHub: [Hemakanthreddy](https://github.com/Hemakanthreddy)

---

If you find this project useful, consider giving it a star!
