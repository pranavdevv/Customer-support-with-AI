"""
Tests for retrieval gating and RAG reply drafting. The Claude client is replaced by a
fake, so these tests make no network calls and need no credentials.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import create_app
from triage.rag import draft_reply
from triage.search import get_search_engine


class FakeClient:
    """Mimics client.beta.messages.create and records each request."""

    def __init__(self, payload=None, stop_reason="end_turn", error=None):
        self.payload = payload or {}
        self.stop_reason = stop_reason
        self.error = error
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            model=kwargs["model"],
            content=[SimpleNamespace(type="text", text=json.dumps(self.payload))],
        )


PASSWORD_TICKET = {
    "subject": "Forgot my password",
    "description": "How do I reset my password? Email me at jane@example.com",
    "intent": "account",
    "priority": "Low",
}
OFF_TOPIC_TICKET = {
    "subject": "Pizza",
    "description": "Can you recommend a good pizza recipe for tonight?",
    "intent": "general",
    "priority": "Low",
}


@pytest.fixture(autouse=True)
def _llm_on(monkeypatch):
    monkeypatch.delenv("RAG_LLM", raising=False)
    monkeypatch.delenv("RAG_MODEL", raising=False)


def test_retrieve_gates_off_topic_queries():
    engine = get_search_engine()
    assert engine.retrieve("can you recommend a good pizza recipe") == []
    hits = engine.retrieve("how do I reset my password", intent="account")
    assert hits and "password" in hits[0]["question"].lower()
    assert all(h["semantic_score"] >= engine.relevance_threshold for h in hits)


def test_off_topic_ticket_escalates_without_model_call():
    fake = FakeClient()
    result = draft_reply(OFF_TOPIC_TICKET, client=fake)
    assert result["status"] == "escalate"
    assert result["mode"] == "none"
    assert fake.calls == []


def test_draft_keeps_only_retrieved_citations_and_masks_email():
    engine = get_search_engine()
    top_id = engine.retrieve("Forgot my password. How do I reset my password?")[0]["id"]
    fake = FakeClient(
        {
            "answerable": True,
            "reply": "Hi! Click 'Forgot Password' on the sign-in page.",
            "cited_faq_ids": [top_id, "faq-does-not-exist", top_id],
            "escalation_reason": "",
        }
    )
    result = draft_reply(PASSWORD_TICKET, client=fake)

    assert result["status"] == "drafted"
    assert result["mode"] == "claude"
    assert [c["id"] for c in result["citations"]] == [top_id]

    request = fake.calls[0]
    prompt = request["messages"][0]["content"]
    assert "jane@example.com" not in prompt and "[email]" in prompt
    assert f'id="{top_id}"' in prompt
    assert request["output_config"]["format"]["type"] == "json_schema"


def test_model_says_unanswerable_escalates():
    fake = FakeClient(
        {"answerable": False, "reply": "", "cited_faq_ids": [], "escalation_reason": "Not covered."}
    )
    result = draft_reply(PASSWORD_TICKET, client=fake)
    assert result["status"] == "escalate"
    assert result["reason"] == "Not covered."


def test_refusal_escalates():
    result = draft_reply(PASSWORD_TICKET, client=FakeClient(stop_reason="refusal"))
    assert result["status"] == "escalate"
    assert "declined" in result["reason"]


def test_api_failure_falls_back_to_template():
    result = draft_reply(PASSWORD_TICKET, client=FakeClient(error=ConnectionError("offline")))
    assert result["status"] == "drafted"
    assert result["mode"] == "template"
    assert result["warning"]
    assert result["citations"][0]["id"] == result["sources"][0]["id"]


def test_rag_llm_off_uses_template(monkeypatch):
    monkeypatch.setenv("RAG_LLM", "off")
    fake = FakeClient()
    result = draft_reply(PASSWORD_TICKET, client=fake)
    assert result["mode"] == "template"
    assert fake.calls == []


@pytest.fixture()
def rag_client(tmp_path: Path):
    flask_app = create_app(db_path=tmp_path / "rag.db", seed=False)
    flask_app.config["TESTING"] = True
    flask_app.config["LLM_CLIENT"] = FakeClient(
        {
            "answerable": True,
            "reply": "Hi! Use the Forgot Password link.",
            "cited_faq_ids": [],
            "escalation_reason": "",
        }
    )
    with flask_app.test_client() as test_client:
        yield test_client


def test_draft_reply_api_flow(rag_client):
    ticket = rag_client.post(
        "/api/tickets",
        json={"subject": PASSWORD_TICKET["subject"], "description": PASSWORD_TICKET["description"]},
    ).get_json()["ticket"]
    tid = ticket["id"]

    assert rag_client.get(f"/api/tickets/{tid}/draft-reply").get_json()["draft"] is None
    assert rag_client.post("/api/tickets/99999/draft-reply").status_code == 404

    created = rag_client.post(f"/api/tickets/{tid}/draft-reply")
    assert created.status_code == 201
    draft = created.get_json()["draft"]
    assert draft["status"] == "drafted"
    assert draft["outcome"] == "pending"
    assert draft["source_ids"]

    latest = rag_client.get(f"/api/tickets/{tid}/draft-reply").get_json()["draft"]
    assert latest["id"] == draft["id"]

    assert rag_client.patch(f"/api/drafts/{draft['id']}", json={"outcome": "bogus"}).status_code == 400
    assert rag_client.patch("/api/drafts/99999", json={"outcome": "sent"}).status_code == 404

    edited = rag_client.patch(
        f"/api/drafts/{draft['id']}",
        json={"outcome": "sent", "final_reply": draft["reply"] + " Thanks!"},
    ).get_json()["draft"]
    assert edited["outcome"] == "edited"
    assert edited["final_reply"].endswith("Thanks!")

    second = rag_client.post(f"/api/tickets/{tid}/draft-reply").get_json()["draft"]
    sent = rag_client.patch(f"/api/drafts/{second['id']}", json={"outcome": "sent"}).get_json()["draft"]
    assert sent["outcome"] == "sent"
