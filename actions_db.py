"""
SQLite helpers for managing action records created via Google Gemini tool calls.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

DB_PATH = Path("actions.db")


@dataclass(frozen=True)
class Action:
    action_id: str
    title: str
    count: int


@dataclass(frozen=True)
class ResponseRecord:
    response_id: int
    content: str


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Return a new SQLite connection with row factory configured."""
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize(db_path: Path = DB_PATH) -> None:
    """Ensure the database and required tables exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS actions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL UNIQUE,
                usage_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS response_actions (
                response_id INTEGER NOT NULL,
                action_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY (response_id, action_id),
                FOREIGN KEY (response_id) REFERENCES responses(id) ON DELETE CASCADE,
                FOREIGN KEY (action_id) REFERENCES actions(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def list_actions(db_path: Path = DB_PATH) -> List[Action]:
    """Fetch all actions ordered by most recent usage."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, usage_count FROM actions ORDER BY usage_count DESC, created_at DESC"
        ).fetchall()
    return [Action(action_id=row["id"], title=row["title"], count=row["usage_count"]) for row in rows]


def create_response(content: str, db_path: Path = DB_PATH) -> ResponseRecord:
    """Persist a Gemini explanation or summary and return the stored record."""
    text = str(content).strip()
    if not text:
        raise ValueError("'content' must be a non-empty string.")

    with _connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO responses (content) VALUES (?)",
            (text,),
        )
        response_id = cursor.lastrowid
        conn.commit()

    return ResponseRecord(response_id=int(response_id), content=text)


def create_action(
    action_id: str,
    title: str,
    db_path: Path = DB_PATH,
    response_id: Optional[int] = None,
) -> Action:
    """Create a new action entry, raising if the identifier or title already exists."""
    if not action_id or not title:
        raise ValueError("Both 'action_id' and 'title' must be provided.")

    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO actions (id, title, usage_count) VALUES (?, ?, 0)",
            (action_id.strip(), title.strip()),
        )
        if response_id is not None:
            conn.execute(
                "INSERT OR IGNORE INTO response_actions (response_id, action_id) VALUES (?, ?)",
                (int(response_id), action_id.strip()),
            )
        conn.commit()

    return Action(action_id=action_id.strip(), title=title.strip(), count=0)


def increment_usage(
    action_id: str,
    db_path: Path = DB_PATH,
    response_id: Optional[int] = None,
) -> Action:
    """Increment the usage count for an existing action and return the updated record."""
    if not action_id:
        raise ValueError("'action_id' must be provided.")

    with _connect(db_path) as conn:
        cursor = conn.execute(
            "UPDATE actions SET usage_count = usage_count + 1 WHERE id = ?", (action_id.strip(),)
        )
        if cursor.rowcount == 0:
            raise KeyError(f"Action with id '{action_id}' does not exist.")

        row = conn.execute(
            "SELECT id, title, usage_count FROM actions WHERE id = ?", (action_id.strip(),)
        ).fetchone()
        if response_id is not None:
            conn.execute(
                "INSERT OR IGNORE INTO response_actions (response_id, action_id) VALUES (?, ?)",
                (int(response_id), action_id.strip()),
            )
        conn.commit()

    if row is None:
        raise KeyError(f"Action with id '{action_id}' does not exist.")

    return Action(action_id=row["id"], title=row["title"], count=row["usage_count"])


def format_existing_actions(actions: Iterable[Action]) -> str:
    """Return a human-readable list of existing actions for prompting Gemini."""
    formatted: List[str] = []
    for action in actions:
        formatted.append(f"- {action.action_id}: {action.title} (count: {action.count})")
    return "\n".join(formatted) if formatted else "- None (no actions recorded yet)"


def record_tool_result(
    result: Tuple[str, dict],
    db_path: Path = DB_PATH,
    response_id: Optional[int] = None,
) -> Action:
    """
    Execute a tool result helper based on the provided function name and arguments.

    Args:
        result: (function_name, arguments) pair obtained from Gemini function call.
    """
    name, arguments = result
    if name == "create_action":
        return create_action(
            action_id=str(arguments.get("id", "")).strip(),
            title=str(arguments.get("title", "")).strip(),
            db_path=db_path,
            response_id=response_id,
        )
    if name == "associate_to_action":
        return increment_usage(
            action_id=str(arguments.get("id", "")).strip(),
            db_path=db_path,
            response_id=response_id,
        )
    raise ValueError(f"Unsupported tool '{name}'")
