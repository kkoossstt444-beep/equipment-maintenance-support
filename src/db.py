# Заявки на перевірку обладнання (SQLite)
import json
import sqlite3
from contextlib import closing
from datetime import datetime

from .data import DATA_DIR

DB_PATH = DATA_DIR / "tickets.db"
STATUSES = ["Нова", "В роботі", "Виконана", "Скасована"]
PRIORITIES = ["Низький", "Середній", "Високий", "Критичний"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    equipment    TEXT NOT NULL,
    priority     TEXT NOT NULL,
    risk         REAL,
    failure_type TEXT,
    anomaly      INTEGER,
    description  TEXT,
    author       TEXT,
    status       TEXT NOT NULL DEFAULT 'Нова',
    readings     TEXT
)
"""


def connect(path=DB_PATH):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute(SCHEMA)
    return con


def add_ticket(equipment, priority, description="", author="", risk=None, failure_type=None,
               anomaly=None, readings=None, path=DB_PATH):
    with closing(connect(path)) as con, con:
        cur = con.execute(
            "INSERT INTO tickets (created_at, equipment, priority, risk, failure_type, anomaly,"
            " description, author, readings) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), equipment, priority, risk, failure_type,
             None if anomaly is None else int(anomaly), description, author,
             json.dumps(readings, ensure_ascii=False) if readings else None),
        )
        return cur.lastrowid


def list_tickets(status=None, path=DB_PATH):
    with closing(connect(path)) as con:
        if status:
            rows = con.execute("SELECT * FROM tickets WHERE status = ? ORDER BY id DESC", (status,))
        else:
            rows = con.execute("SELECT * FROM tickets ORDER BY id DESC")
        return [dict(r) for r in rows]


def set_status(ticket_id, status, path=DB_PATH):
    if status not in STATUSES:
        raise ValueError(status)
    with closing(connect(path)) as con, con:
        con.execute("UPDATE tickets SET status = ? WHERE id = ?", (status, ticket_id))
