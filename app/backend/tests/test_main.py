import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from database import Base
import main

test_engine = create_engine(
    "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
)
TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
Base.metadata.create_all(test_engine)


def _override_get_db():
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


main.app.dependency_overrides[main.get_db] = _override_get_db
client = TestClient(main.app)


@pytest.fixture(autouse=True)
def no_groq(monkeypatch):
    """Keeps these tests deterministic, free and offline regardless of whether
    a real GROQ_API_KEY is configured in this environment."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    main.rag._groq_client = None
    main.rag._groq_unavailable = True


@pytest.fixture
def auth_header():
    email = "pytest_user@example.com"
    client.post("/auth/register", json={"email": email, "password": "secret123", "display_name": "Pytest"})
    res = client.post("/auth/login", json={"email": email, "password": "secret123"})
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_register_then_login():
    res = client.post(
        "/auth/register",
        json={"email": "newuser@example.com", "password": "secret123", "display_name": "New"},
    )
    assert res.status_code == 200
    assert res.json()["display_name"] == "New"

    res = client.post("/auth/login", json={"email": "newuser@example.com", "password": "secret123"})
    assert res.status_code == 200
    assert "access_token" in res.json()


def test_register_duplicate_email_rejected():
    client.post(
        "/auth/register",
        json={"email": "dup@example.com", "password": "secret123", "display_name": "A"},
    )
    res = client.post(
        "/auth/register",
        json={"email": "dup@example.com", "password": "other", "display_name": "B"},
    )
    assert res.status_code == 400


def test_login_wrong_password_rejected():
    client.post(
        "/auth/register",
        json={"email": "wrongpw@example.com", "password": "secret123", "display_name": "A"},
    )
    res = client.post("/auth/login", json={"email": "wrongpw@example.com", "password": "nope"})
    assert res.status_code == 401


def test_protected_route_requires_token():
    res = client.get("/me")
    assert res.status_code == 401


def test_me_reflects_registration(auth_header):
    res = client.get("/me", headers=auth_header)
    assert res.status_code == 200
    assert res.json()["email"] == "pytest_user@example.com"


def test_update_me_persists_profile_fields(auth_header):
    res = client.patch("/me", json={"age": 22, "weight_kg": 60.5, "skin_type": "mixte"}, headers=auth_header)
    assert res.status_code == 200
    body = res.json()
    assert body["age"] == 22
    assert body["weight_kg"] == 60.5
    assert body["skin_type"] == "mixte"

    res = client.get("/me", headers=auth_header)
    assert res.json()["skin_type"] == "mixte"


def test_conversation_crud_flow(auth_header):
    res = client.post("/conversations", headers=auth_header)
    assert res.status_code == 200
    conv_id = res.json()["id"]
    assert res.json()["title"] == "Nouvelle discussion"

    res = client.get("/conversations", headers=auth_header)
    assert any(c["id"] == conv_id for c in res.json())

    res = client.delete(f"/conversations/{conv_id}", headers=auth_header)
    assert res.status_code == 200

    res = client.get("/conversations", headers=auth_header)
    assert all(c["id"] != conv_id for c in res.json())


def test_delete_missing_conversation_404(auth_header):
    res = client.delete("/conversations/999999", headers=auth_header)
    assert res.status_code == 404


def test_chat_creates_conversation_and_replies(auth_header):
    res = client.post("/chat", json={"message": "j'ai de l'acné"}, headers=auth_header)
    assert res.status_code == 200
    body = res.json()
    assert "Acné" in body["reply"]
    assert body["assistant_name"] == "Sasha"
    conv_id = body["conversation_id"]

    res = client.get(f"/chat/history?conversation_id={conv_id}", headers=auth_header)
    roles = [m["role"] for m in res.json()]
    assert roles == ["user", "assistant"]


def test_chat_titles_conversation_from_first_message(auth_header):
    res = client.post("/chat", json={"message": "Pourquoi ai-je des points noirs ?"}, headers=auth_header)
    conv_id = res.json()["conversation_id"]
    res = client.get("/conversations", headers=auth_header)
    title = next(c["title"] for c in res.json() if c["id"] == conv_id)
    assert title.startswith("Pourquoi ai-je des points noirs")


def test_open_chat_for_missing_scan_404(auth_header):
    res = client.post("/scan/999999/open-chat", headers=auth_header)
    assert res.status_code == 404


def test_concerns_scope_lists_all_kb_entries():
    res = client.get("/concerns-scope")
    assert res.status_code == 200
    body = res.json()
    assert "acne" in body
    assert body["acne"]["status"] == "supported"
    assert "rougeurs_sensibilite" in body


def test_assistant_info():
    res = client.get("/assistant-info")
    assert res.json() == {"name": "Sasha"}


def test_health_ok():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_metrics_endpoint_exposes_prometheus_format():
    client.get("/health")
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "http_requests_total" in res.text


def test_metrics_label_by_route_template_not_resolved_url(auth_header):
    client.get("/scan/111", headers=auth_header)
    client.get("/scan/222", headers=auth_header)
    body = client.get("/metrics").text
    assert 'path="/scan/{scan_id}"' in body
    assert 'path="/scan/111"' not in body
    assert 'path="/scan/222"' not in body


def test_monitoring_endpoint_shape():
    res = client.get("/monitoring")
    assert res.status_code == 200
    body = res.json()
    assert set(body) == {"n_scans_considered", "mean_confidence", "retrain_needed", "reasons"}
    assert isinstance(body["retrain_needed"], bool)


def test_monitoring_dashboard_served_as_static_file():
    res = client.get("/static/monitoring.html")
    assert res.status_code == 200
    assert "Monitoring" in res.text
