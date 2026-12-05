# Job Application Tracker

A web-based Job Application Tracking System built using **Python, FastAPI, and PostgreSQL**.

This project helps users manage and track their job applications through REST APIs and a simple web interface.

## 🚀 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| FastAPI | REST API development |
| PostgreSQL | Relational database |
| HTML | Frontend structure |
| CSS | Frontend styling |
| JavaScript | Frontend functionality |
| Git & GitHub | Version control |

## 📁 Project Structure

```text
job-application-tracker/
│
├── app/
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
├── requirements.txt
└── README.md
```

## ✨ Features

- Manage job applications through REST APIs.
- Create and retrieve job application records.
- FastAPI-based backend architecture.
- PostgreSQL database integration.
- Frontend built using HTML, CSS, and JavaScript.
- API documentation using Swagger UI.
- Application health-check endpoint.

## 🏗️ Architecture

```text
          User
            |
            v
    Frontend Interface
     (HTML/CSS/JS)
            |
            v
      FastAPI Backend
            |
            v
        PostgreSQL
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Hemakanthreddy/job-application-tracker.git
cd job-application-tracker
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure PostgreSQL

Make sure PostgreSQL is installed and running.

Configure the database connection according to the settings in `app/database.py`.

### 5. Start the Application

```bash
uvicorn app.main:app --reload
```

## 🌐 Application URLs

| Service | URL |
|---|---|
| Frontend / Application | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Applications API | http://localhost:8000/applications |
| Health Check | http://localhost:8000/health |

## 🎯 Project Objectives

- Backend development using Python and FastAPI.
- Designing and implementing REST APIs.
- Relational database management using PostgreSQL.
- Frontend development using HTML, CSS, and JavaScript.
- Application development and debugging.
- Version control using Git and GitHub.

## 👨‍💻 Author

**Hemakanth Reddy**

B.Tech Electronics and Communication Engineering

GitHub: [Hemakanthreddy](https://github.com/Hemakanthreddy)

---

⭐ If you find this project useful, consider giving it a star!
