"""
SQLite persistence layer for support tickets.
Uses built-in sqlite3 with parameterised queries only, manages schema creation,
CRUD/filtering queries, aggregate stats, and first-run sample ticket seeding.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "tickets.db"

VALID_INTENTS = ("billing", "technical", "account", "shipping", "refund", "general")
VALID_PRIORITIES = ("High", "Medium", "Low")
VALID_STATUSES = ("Open", "In Progress", "Resolved")

SAMPLE_TICKETS = [
    (
        "Charged twice for monthly plan",
        "I noticed two identical $29 charges on my credit card statement this morning. Please reverse the duplicate charge ASAP.",
    ),
    (
        "Dashboard crashes on Android",
        "Every time I open the analytics dashboard on my Pixel phone the app freezes and crashes immediately.",
    ),
    (
        "Cannot login after 2FA phone switch",
        "I got a new phone and lost my authenticator app. I cannot login to my account and need access urgently!",
    ),
    (
        "Package marked delivered but missing",
        "Tracking for order #48291 says delivered yesterday afternoon, but nothing was left at my front door.",
    ),
    (
        "Defective headphones refund request",
        "The left speaker stopped working after two days. I want to return them for a full refund.",
    ),
    (
        "Student discount availability",
        "Just wondering if you offer any student or university discount on your annual plans, no rush.",
    ),
    (
        "API returning 500 errors on export",
        "Our nightly CSV export job has been down for an hour with 500 Internal Server Error responses.",
    ),
    (
        "Update account billing email",
        "When you get a chance, please let me know how to change the email address on my account.",
    ),
]


def _get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a sqlite3.Row ticket record into a JSON-serializable dict."""
    reasons_raw = row["priority_reasons"]
    try:
        reasons = json.loads(reasons_raw) if reasons_raw else []
    except json.JSONDecodeError:
        reasons = []

    return {
        "id": row["id"],
        "subject": row["subject"],
        "description": row["description"],
        "intent": row["intent"],
        "confidence": row["confidence"],
        "needs_review": bool(row["needs_review"]),
        "priority": row["priority"],
        "priority_reasons": reasons,
        "status": row["status"],
        "intent_overridden": bool(row["intent_overridden"]),
        "priority_overridden": bool(row["priority_overridden"]),
        "created_at": row["created_at"],
    }


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the tickets table if it does not already exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                description TEXT NOT NULL,
                intent TEXT,
                confidence REAL,
                needs_review INTEGER,
                priority TEXT,
                priority_reasons TEXT,
                status TEXT DEFAULT 'Open',
                intent_overridden INTEGER DEFAULT 0,
                priority_overridden INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def create_ticket(
    subject: str,
    description: str,
    intent: str,
    confidence: float,
    needs_review: bool,
    priority: str,
    priority_reasons: list[str],
    status: str = "Open",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert a triaged ticket and return the saved record."""
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets (
                subject, description, intent, confidence, needs_review,
                priority, priority_reasons, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                subject,
                description,
                intent,
                confidence,
                int(needs_review),
                priority,
                json.dumps(priority_reasons),
                status,
            ),
        )
        conn.commit()
        ticket_id = cursor.lastrowid
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
    return _row_to_dict(row)


def get_ticket(
    ticket_id: int, db_path: Path | str = DEFAULT_DB_PATH
) -> dict[str, Any] | None:
    """Fetch a single ticket by ID, or None if not found."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
    return _row_to_dict(row) if row is not None else None


def list_tickets(
    intent: str = "",
    priority: str = "",
    status: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """List tickets filtered by optional intent, priority, and status, newest first."""
    clauses: list[str] = []
    params: list[Any] = []

    if intent:
        clauses.append("intent = ?")
        params.append(intent)
    if priority:
        clauses.append("priority = ?")
        params.append(priority)
    if status:
        clauses.append("status = ?")
        params.append(status)

    query = "SELECT * FROM tickets"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id DESC"

    with _get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(row) for row in rows]


def update_ticket(
    ticket_id: int,
    status: str | None = None,
    intent: str | None = None,
    priority: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Update status, intent, or priority on a ticket, recording override flags."""
    updates: list[str] = []
    params: list[Any] = []

    if status is not None:
        updates.append("status = ?")
        params.append(status)
    if intent is not None:
        updates.append("intent = ?")
        params.append(intent)
        updates.append("intent_overridden = 1")
    if priority is not None:
        updates.append("priority = ?")
        params.append(priority)
        updates.append("priority_overridden = 1")

    if not updates:
        return get_ticket(ticket_id, db_path=db_path)

    params.append(ticket_id)
    sql = f"UPDATE tickets SET {', '.join(updates)} WHERE id = ?"

    with _get_connection(db_path) as conn:
        cursor = conn.execute(sql, params)
        conn.commit()
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
    return _row_to_dict(row) if row is not None else None


def get_stats(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return aggregate ticket counts grouped by intent, priority, and status."""
    by_intent = {key: 0 for key in VALID_INTENTS}
    by_priority = {key: 0 for key in VALID_PRIORITIES}
    by_status = {key: 0 for key in VALID_STATUSES}

    with _get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        for row in conn.execute(
            "SELECT intent, COUNT(*) AS cnt FROM tickets GROUP BY intent"
        ):
            if row["intent"] in by_intent:
                by_intent[row["intent"]] = row["cnt"]
        for row in conn.execute(
            "SELECT priority, COUNT(*) AS cnt FROM tickets GROUP BY priority"
        ):
            if row["priority"] in by_priority:
                by_priority[row["priority"]] = row["cnt"]
        for row in conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM tickets GROUP BY status"
        ):
            if row["status"] in by_status:
                by_status[row["status"]] = row["cnt"]

    return {
        "total": total,
        "by_intent": by_intent,
        "by_priority": by_priority,
        "by_status": by_status,
    }


def seed_if_empty(
    triage_fn: Callable[[str, str], dict[str, Any]],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Seed 8 sample tickets through the NLP pipeline when the database is empty."""
    with _get_connection(db_path) as conn:
        existing = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    if existing > 0:
        return 0

    for subject, description in SAMPLE_TICKETS:
        result = triage_fn(subject, description)
        create_ticket(
            subject=subject,
            description=description,
            intent=result["intent"],
            confidence=result["confidence"],
            needs_review=result["needs_review"],
            priority=result["priority"],
            priority_reasons=result["priority_reasons"],
            db_path=db_path,
        )
    return len(SAMPLE_TICKETS)
