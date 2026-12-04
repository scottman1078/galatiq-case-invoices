"""Local SQLite: the 'legacy' inventory system, the vendor master, the payment ledger and the run log."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import DB_PATH
from .normalize import squash

# Inventory from the case brief, plus catalog prices so price variance can be checked.
INVENTORY = [
    ("WidgetA", 15, 250.00),
    ("WidgetB", 10, 500.00),
    ("GadgetX", 5, 750.00),
    ("FakeItem", 0, 1000.00),
]

# Mock vendor master. Assumption: the vendors on the clean sample invoices are approved suppliers.
# Deliberately absent: Fraudster LLC, NoProd Industries, and QuickShip Distributers (only its old
# name, FastShip Ltd., is on file, so a renamed vendor is caught).
VENDORS = [
    "Widgets Inc.", "Gadgets Co.", "Precision Parts Ltd.", "Global Supply Chain Partners",
    "Acme Industrial Supplies", "MegaWidgets Corp", "Consolidated Materials Group",
    "Summit Manufacturing Co.", "FastShip Ltd.", "Atlas Industrial Supply",
    "TechParts International", "Reliable Components Inc.",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS inventory (item TEXT PRIMARY KEY, stock INTEGER NOT NULL, unit_price REAL);
CREATE TABLE IF NOT EXISTS vendors (name TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'approved');
CREATE TABLE IF NOT EXISTS payments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_key TEXT NOT NULL,
    vendor TEXT NOT NULL,
    amount REAL NOT NULL,
    currency TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,           -- pending (claimed, bank call in flight) | sent | failed
    run_id TEXT NOT NULL,
    paid_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notifications_read (run_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    source_file TEXT NOT NULL,
    invoice_key TEXT,
    status TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def seed(path: Path = DB_PATH, reset: bool = False) -> None:
    with connect(path) as conn:
        if reset:
            conn.executescript("DELETE FROM payments; DELETE FROM runs; DELETE FROM inventory; DELETE FROM vendors; "
                               "DELETE FROM notifications_read; DELETE FROM meta;")
        conn.executemany("INSERT OR IGNORE INTO inventory VALUES (?, ?, ?)", INVENTORY)
        conn.executemany("INSERT OR IGNORE INTO vendors (name) VALUES (?)", [(v,) for v in VENDORS])


def inventory(conn: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    return {r["item"]: r for r in conn.execute("SELECT * FROM inventory")}


def vendor_names(conn: sqlite3.Connection) -> list[str]:
    return [r["name"] for r in conn.execute("SELECT name FROM vendors WHERE status = 'approved'")]


def payments_for(conn: sqlite3.Connection, invoice_key: str, vendor: str | None = None) -> list[sqlite3.Row]:
    """Pending and sent payments against an invoice number, from this vendor when one is given."""
    rows = conn.execute("SELECT * FROM payments WHERE invoice_key = ? AND status != 'failed' ORDER BY id",
                        (invoice_key,))
    return [r for r in rows if vendor is None or squash(r["vendor"]) == squash(vendor)]


def vendor_history(conn: sqlite3.Connection, vendor: str) -> list[dict]:
    rows = conn.execute(
        "SELECT invoice_key, amount, currency, status, paid_at FROM payments WHERE lower(vendor) = lower(?) ORDER BY id",
        (vendor,),
    )
    return [dict(r) for r in rows]


def claim_payment(conn: sqlite3.Connection, *, invoice_key: str, vendor: str, amount: float,
                  currency: str, idempotency_key: str, run_id: str) -> None:
    """Commit a 'pending' row BEFORE calling the bank. The UNIQUE key makes a second claim fail, in this
    process or any other, so a retry after a crash can never send the money twice."""
    with conn:
        conn.execute(
            "INSERT INTO payments (invoice_key, vendor, amount, currency, idempotency_key, status, run_id, paid_at) "
            "VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)",
            (invoice_key, vendor, amount, currency, idempotency_key, run_id, now()),
        )


def set_payment_status(conn: sqlite3.Connection, idempotency_key: str, status: str) -> None:
    with conn:
        conn.execute("UPDATE payments SET status = ? WHERE idempotency_key = ?", (status, idempotency_key))


def paid_total(conn: sqlite3.Connection) -> float:
    return conn.execute("SELECT coalesce(sum(amount), 0) FROM payments WHERE status = 'sent' AND currency = 'USD'"
                        ).fetchone()[0]


def save_run(conn: sqlite3.Connection, result) -> None:
    key = result.invoice.invoice_number if result.invoice else None
    conn.execute(
        "INSERT OR REPLACE INTO runs (run_id, source_file, invoice_key, status, result_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (result.run_id, result.source_file, key, result.status.value, result.model_dump_json(), now()),
    )


def list_runs(conn: sqlite3.Connection) -> list[dict]:
    return [json.loads(r["result_json"]) | {"created_at": r["created_at"]}
            for r in conn.execute("SELECT * FROM runs ORDER BY created_at DESC")]


def get_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
    r = conn.execute("SELECT result_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return json.loads(r["result_json"]) if r else None


# In the order the bell groups them: what needs action first.
NOTIFY = {"needs_review": "Waiting for your decision", "rejected": "Stopped before payment"}


def notifications(conn: sqlite3.Connection) -> list[dict]:
    """The bell: one item per invoice that needs a person or was refused, read state kept here, not in a browser."""
    seen_at = (conn.execute("SELECT value FROM meta WHERE key = 'notifications_seen_at'").fetchone() or [""])[0]
    read = {r[0] for r in conn.execute("SELECT run_id FROM notifications_read")}
    out = []
    for run in list_runs(conn):
        if run["status"] not in NOTIFY:
            continue
        inv = run.get("invoice") or {}
        top = next((i for i in run["issues"] if i["severity"] != "info"), None)
        out.append({"run_id": run["run_id"], "kind": NOTIFY[run["status"]], "at": run["created_at"],
                    "unread": run["run_id"] not in read and run["created_at"] > seen_at,
                    "title": f"{inv.get('invoice_number') or 'Invoice'} · {inv.get('vendor') or 'Unknown vendor'}",
                    "amount": inv.get("total"), "currency": inv.get("currency") or "USD",
                    "detail": top["message"] if top else ""})
    return out


def mark_read(conn: sqlite3.Connection, run_id: str | None) -> None:
    with conn:
        if run_id:
            conn.execute("INSERT OR IGNORE INTO notifications_read VALUES (?)", (run_id,))
        else:
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('notifications_seen_at', ?)", (now(),))


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
