"""
Automated pytest suite covering text preprocessing, intent classification,
priority rules, hybrid FAQ search, and Flask API endpoints.
"""

from pathlib import Path

import pytest

from app import create_app
from triage.classifier import predict
from triage.preprocess import clean
from triage.priority import score_priority
from triage.search import search


def test_clean_replaces_entities_and_keeps_negation():
    raw = "Check https://example.com/order?id=123 or email support@example.com for order #98765, do not cancel"
    cleaned = clean(raw)
    assert "<url>" in cleaned
    assert "<email>" in cleaned
    assert "<num>" in cleaned
    assert "not" in cleaned.split()


def test_classifier_predicts_payment():
    intent, confidence = predict("My payment was declined at checkout")
    assert intent == "payment"
    assert 0.0 < confidence <= 1.0


def test_priority_rules_high_and_low():
    high_res = score_priority("URGENT I cannot login and lost data!!!")
    assert high_res["priority"] == "High"
    assert high_res["score"] >= 4
    assert len(high_res["reasons"]) >= 1

    low_res = score_priority("just wondering about your opening hours, no rush")
    assert low_res["priority"] == "Low"
    assert low_res["score"] < 2


def test_hybrid_search_password_reset():
    results = search("how to reset my password", mode="hybrid", k=3)
    assert len(results) == 3
    top_text = f"{results[0]['question']} {results[0]['answer']}".lower()
    assert "password" in top_text


@pytest.fixture()
def client(tmp_path: Path):
    test_db = tmp_path / "test_tickets.db"
    flask_app = create_app(db_path=test_db, seed=False)
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


def test_post_ticket_empty_subject_returns_400(client):
    resp = client.post(
        "/api/tickets",
        json={"subject": "", "description": "Something is broken"},
    )
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_ticket_lifecycle_and_api_endpoints(client):
    # Create ticket
    create_resp = client.post(
        "/api/tickets",
        json={
            "subject": "Payment failing",
            "description": "My payment keeps getting declined at checkout, urgent!",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.get_json()
    ticket_id = created["ticket"]["id"]
    assert created["ticket"]["intent"] == "payment"
    assert created["ticket"]["priority"] == "High"
    assert len(created["suggestions"]) == 3

    # Patch status and override intent
    patch_resp = client.patch(
        f"/api/tickets/{ticket_id}",
        json={"status": "In Progress", "intent": "refund"},
    )
    assert patch_resp.status_code == 200
    patched = patch_resp.get_json()["ticket"]
    assert patched["status"] == "In Progress"
    assert patched["intent"] == "refund"
    assert patched["intent_overridden"] is True
    assert patched["priority_overridden"] is False

    # Suggestions, stats, search, classify, model-info
    assert client.get(f"/api/tickets/{ticket_id}/suggestions").status_code == 200
    assert client.get("/api/tickets/99999/suggestions").status_code == 404
    assert client.get("/api/stats").get_json()["total"] == 1
    assert client.get("/api/model-info").status_code == 200
    assert (
        client.post("/api/classify", json={"text": "App crashes on Android"}).status_code
        == 200
    )


def test_intents_match_trained_model():
    """The app's intent list must match the classes the saved model predicts."""
    from triage.classifier import load_model
    from triage.db import VALID_INTENTS

    assert sorted(load_model()["pipeline"].classes_) == sorted(VALID_INTENTS)

