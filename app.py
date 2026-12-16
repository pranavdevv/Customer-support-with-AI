"""
Flask web application and JSON API for the AI-assisted customer support ticket triage system.
Connects the NLP classification, priority scoring, FAQ search, and SQLite storage
layers, and serves the single-page frontend.
"""

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from triage.classifier import classify_ticket, get_model_info
from triage.db import (
    DEFAULT_DB_PATH,
    VALID_INTENTS,
    VALID_PRIORITIES,
    VALID_DRAFT_OUTCOMES,
    VALID_STATUSES,
    create_draft,
    create_ticket,
    get_latest_draft,
    get_stats,
    get_ticket,
    init_db,
    list_tickets,
    seed_if_empty,
    update_draft_outcome,
    update_ticket,
)
from triage.priority import score_priority
from triage.rag import draft_reply
from triage.search import get_search_engine, search


def run_triage_pipeline(subject: str, description: str) -> dict[str, Any]:
    """Run intent classification, priority scoring, and FAQ matching for a ticket."""
    combined_text = f"{subject}. {description}"
    cls_result = classify_ticket(combined_text)
    prio_result = score_priority(combined_text, intent=cls_result["intent"])
    suggestions = search(combined_text, mode="hybrid", k=3)
    return {
        "intent": cls_result["intent"],
        "confidence": cls_result["confidence"],
        "needs_review": cls_result["needs_review"],
        "priority": prio_result["priority"],
        "priority_score": prio_result["score"],
        "priority_reasons": prio_result["reasons"],
        "suggestions": suggestions,
    }


def create_app(db_path: Path | str = DEFAULT_DB_PATH, seed: bool = True) -> Flask:
    """Application factory so tests can inject an isolated SQLite database."""
    flask_app = Flask(__name__)
    flask_app.config["DB_PATH"] = Path(db_path)
    # Optional injected Anthropic client (tests pass a fake); None = create one per call.
    flask_app.config.setdefault("LLM_CLIENT", None)

    init_db(flask_app.config["DB_PATH"])
    # Warm up the FAQ search index once at startup rather than on the first request.
    get_search_engine()
    if seed:
        seed_if_empty(run_triage_pipeline, db_path=flask_app.config["DB_PATH"])

    @flask_app.get("/")
    def index():
        return render_template("index.html")

    @flask_app.get("/api/tickets")
    def api_list_tickets():
        intent = request.args.get("intent", "").strip()
        priority = request.args.get("priority", "").strip()
        status = request.args.get("status", "").strip()
        tickets = list_tickets(
            intent=intent,
            priority=priority,
            status=status,
            db_path=flask_app.config["DB_PATH"],
        )
        return jsonify({"tickets": tickets})

    @flask_app.post("/api/tickets")
    def api_create_ticket():
        payload = request.get_json(silent=True) or {}
        subject = str(payload.get("subject", "")).strip()
        description = str(payload.get("description", "")).strip()

        if not subject or not description:
            return (
                jsonify({"error": "Both 'subject' and 'description' are required."}),
                400,
            )

        triage_result = run_triage_pipeline(subject, description)
        ticket = create_ticket(
            subject=subject,
            description=description,
            intent=triage_result["intent"],
            confidence=triage_result["confidence"],
            needs_review=triage_result["needs_review"],
            priority=triage_result["priority"],
            priority_reasons=triage_result["priority_reasons"],
            db_path=flask_app.config["DB_PATH"],
        )
        return (
            jsonify(
                {
                    "ticket": ticket,
                    "suggestions": triage_result["suggestions"],
                }
            ),
            201,
        )

    @flask_app.patch("/api/tickets/<int:ticket_id>")
    def api_update_ticket(ticket_id: int):
        payload = request.get_json(silent=True) or {}
        status = payload.get("status")
        intent = payload.get("intent")
        priority = payload.get("priority")

        if status is None and intent is None and priority is None:
            return (
                jsonify({"error": "Provide at least one of status, intent, or priority."}),
                400,
            )
        if status is not None and status not in VALID_STATUSES:
            return jsonify({"error": f"Invalid status '{status}'."}), 400
        if intent is not None and intent not in VALID_INTENTS:
            return jsonify({"error": f"Invalid intent '{intent}'."}), 400
        if priority is not None and priority not in VALID_PRIORITIES:
            return jsonify({"error": f"Invalid priority '{priority}'."}), 400

        updated = update_ticket(
            ticket_id=ticket_id,
            status=status,
            intent=intent,
            priority=priority,
            db_path=flask_app.config["DB_PATH"],
        )
        if updated is None:
            return jsonify({"error": f"Ticket {ticket_id} not found."}), 404
        return jsonify({"ticket": updated})

    @flask_app.get("/api/tickets/<int:ticket_id>/suggestions")
    def api_ticket_suggestions(ticket_id: int):
        ticket = get_ticket(ticket_id, db_path=flask_app.config["DB_PATH"])
        if ticket is None:
            return jsonify({"error": f"Ticket {ticket_id} not found."}), 404

        combined_text = f"{ticket['subject']}. {ticket['description']}"
        suggestions = search(combined_text, mode="hybrid", k=3)
        return jsonify({"ticket_id": ticket_id, "suggestions": suggestions})

    @flask_app.post("/api/tickets/<int:ticket_id>/draft-reply")
    def api_create_draft(ticket_id: int):
        ticket = get_ticket(ticket_id, db_path=flask_app.config["DB_PATH"])
        if ticket is None:
            return jsonify({"error": f"Ticket {ticket_id} not found."}), 404

        result = draft_reply(ticket, client=flask_app.config.get("LLM_CLIENT"))
        draft = create_draft(ticket_id, result, db_path=flask_app.config["DB_PATH"])
        return jsonify({"draft": draft, "sources": result["sources"]}), 201

    @flask_app.get("/api/tickets/<int:ticket_id>/draft-reply")
    def api_get_draft(ticket_id: int):
        if get_ticket(ticket_id, db_path=flask_app.config["DB_PATH"]) is None:
            return jsonify({"error": f"Ticket {ticket_id} not found."}), 404
        draft = get_latest_draft(ticket_id, db_path=flask_app.config["DB_PATH"])
        return jsonify({"draft": draft})

    @flask_app.patch("/api/drafts/<int:draft_id>")
    def api_update_draft(draft_id: int):
        payload = request.get_json(silent=True) or {}
        outcome = payload.get("outcome")
        final_reply = payload.get("final_reply")
        if outcome not in VALID_DRAFT_OUTCOMES:
            return (
                jsonify({"error": f"outcome must be one of: {', '.join(VALID_DRAFT_OUTCOMES)}"}),
                400,
            )
        if final_reply is not None and not isinstance(final_reply, str):
            return jsonify({"error": "'final_reply' must be a string."}), 400

        updated = update_draft_outcome(
            draft_id, outcome, final_reply=final_reply, db_path=flask_app.config["DB_PATH"]
        )
        if updated is None:
            return jsonify({"error": f"Draft {draft_id} not found."}), 404
        return jsonify({"draft": updated})

    @flask_app.get("/api/search")
    def api_search():
        query = request.args.get("q", "").strip()
        mode = request.args.get("mode", "hybrid").strip().lower() or "hybrid"
        if mode not in ("keyword", "semantic", "hybrid"):
            return (
                jsonify({"error": "mode must be one of: keyword, semantic, hybrid"}),
                400,
            )

        engine = get_search_engine()
        results = engine.search(query, mode=mode, k=3) if query else []
        return jsonify(
            {
                "query": query,
                "mode": mode,
                "semantic_backend": engine.semantic_backend,
                "results": results,
            }
        )

    @flask_app.get("/api/stats")
    def api_stats():
        return jsonify(get_stats(db_path=flask_app.config["DB_PATH"]))

    @flask_app.get("/api/model-info")
    def api_model_info():
        return jsonify(get_model_info())

    @flask_app.post("/api/classify")
    def api_classify():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        if not text:
            return jsonify({"error": "'text' is required."}), 400

        cls_result = classify_ticket(text)
        prio_result = score_priority(text, intent=cls_result["intent"])
        return jsonify(
            {
                "intent": cls_result["intent"],
                "confidence": cls_result["confidence"],
                "needs_review": cls_result["needs_review"],
                "priority": prio_result["priority"],
                "priority_score": prio_result["score"],
                "priority_reasons": prio_result["reasons"],
            }
        )

    return flask_app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
