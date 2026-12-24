import os

# Always use an in-memory SQLite database for tests, even if a real
# DATABASE_URL exists in the environment or in .env. This guarantees the
# test suite can never touch real data.
os.environ["DATABASE_URL"] = "sqlite://"
# Likewise, tests always use the free rule-based AI engine, even if a
# developer's .env selects a real model.
os.environ["AI_PROVIDER"] = "mock"
# The trained email model has its own tests; everything else stays on the
# plain rules so results are the same on every machine.
os.environ["EMAIL_MODEL"] = "off"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import Base, engine  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_database():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture(autouse=True)
def isolated_feedback_file(tmp_path, monkeypatch):
    """Tests must never write feedback into the real data folder."""
    monkeypatch.setenv("AI_FEEDBACK_FILE", str(tmp_path / "feedback.jsonl"))


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def make_application(client):
    def _make(**overrides):
        payload = {
            "company": "Acme",
            "role": "Backend Intern",
            "status": "Applied",
            "applied_on": "2026-12-01",
        }
        payload.update(overrides)
        response = client.post("/applications", json=payload)
        assert response.status_code == 201, response.text
        return response.json()

    return _make
