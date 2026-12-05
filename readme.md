# Job Application Tracker

A containerized Job Application Tracking System built using **Python, FastAPI, PostgreSQL, Docker, Prometheus, and Grafana**.

This project helps users manage job applications through REST APIs while demonstrating backend development, database integration, containerization, and application monitoring.

## 🚀 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| FastAPI | REST API development |
| SQLAlchemy | ORM and database operations |
| PostgreSQL | Relational database |
| HTML, CSS, JavaScript | Frontend |
| Docker | Application containerization |
| Docker Compose | Multi-container orchestration |
| Prometheus | Metrics collection |
| Grafana | Monitoring and visualization |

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
├── grafana/
│   └── provisioning/
│       └── datasources/
│           └── prometheus.yml
│
├── monitoring/
│   └── prometheus.yml
│
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## ✨ Features

- Manage job applications through REST APIs.
- FastAPI-based backend architecture.
- PostgreSQL database integration.
- SQLAlchemy ORM for database operations.
- Frontend built with HTML, CSS, and JavaScript.
- Dockerized application deployment.
- Multi-container management using Docker Compose.
- Application health-check endpoint.
- Prometheus metrics endpoint.
- Grafana integration for monitoring.

## 🏗️ Architecture

```text
             User
               |
               v
       Frontend (HTML/CSS/JS)
               |
               v
        FastAPI Backend
               |
               v
       SQLAlchemy ORM
               |
               v
          PostgreSQL
               
       Monitoring Stack
               |
          Prometheus
               |
            Grafana
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Hemakanthreddy/job-application-tracker.git
```

```bash
cd job-application-tracker
```

### 2. Start the Application

Make sure Docker and Docker Compose are installed.

```bash
docker compose up --build -d
```

### 3. Verify Running Containers

```bash
docker compose ps
```

### 4. Access the Application

| Service | URL |
|---|---|
| Frontend / API | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Applications API | http://localhost:8000/applications |
| Health Check | http://localhost:8000/health |
| Prometheus Metrics | http://localhost:8000/metrics |
| Grafana | http://localhost:3000 |

## 📊 Monitoring

This project integrates Prometheus and Grafana to demonstrate application monitoring.

**Prometheus**
- Collects application metrics.
- Monitors application availability.
- Scrapes metrics from the FastAPI application.

**Grafana**
- Connects to Prometheus as a data source.
- Provides a platform for monitoring and visualizing metrics.

## 🐳 Docker Commands

Start containers:

```bash
docker compose up -d
```

Rebuild containers:

```bash
docker compose up --build -d
```

View running containers:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f
```

Stop containers:

```bash
docker compose down
```

Stop containers and remove volumes:

```bash
docker compose down -v
```

**Warning:** The last command deletes persisted database volume data.

## 🎯 Project Objectives

This project was developed to gain practical experience in:

- Backend development using Python and FastAPI.
- Designing and integrating REST APIs.
- Relational database management using PostgreSQL.
- Containerization using Docker.
- Multi-container orchestration using Docker Compose.
- Application monitoring using Prometheus and Grafana.
- Understanding application deployment and troubleshooting.

## 🔮 Future Improvements

- JWT-based authentication and authorization.
- AWS cloud deployment.
- CI/CD pipeline using Jenkins.
- Automated testing with Pytest.
- Advanced Grafana dashboards and alerting.
- Kubernetes deployment.

## 👨‍💻 Author

**Hemakanth Reddy**

B.Tech Electronics and Communication Engineering

GitHub: [Hemakanthreddy](https://github.com/Hemakanthreddy)

---

⭐ If you find this project useful, consider giving it a star!
