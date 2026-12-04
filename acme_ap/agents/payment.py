"""Payment agent: pays approved invoices exactly once, logs rejections with their reasoning."""

from __future__ import annotations

import hashlib
import sqlite3

from .. import db
from ..schemas import Decision, Invoice


def mock_payment(vendor, amount):
    """The banking API from the case brief, unchanged."""
    print(f"Paid {amount} to {vendor}")
    return {"status": "success"}


def idempotency_key(inv: Invoice) -> str:
    raw = f"{inv.invoice_number}|{(inv.vendor or '').lower()}|{inv.total:.2f}|{inv.currency}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def pay(inv: Invoice, run_id: str, conn: sqlite3.Connection, log) -> dict:
    key = idempotency_key(inv)
    if conn.execute("SELECT 1 FROM payments WHERE idempotency_key = ?", (key,)).fetchone():
        # Validation should already have blocked this; the ledger is the last line of defence.
        log("payment", f"Idempotency key {key} already paid; payment NOT sent again")
        return {"status": "skipped_duplicate", "idempotency_key": key}
    response = mock_payment(inv.vendor, inv.total)
    if response.get("status") != "success":
        raise RuntimeError(f"Payment API returned {response}")
    db.record_payment(conn, invoice_key=inv.invoice_number, vendor=inv.vendor, amount=inv.total,
                      currency=inv.currency, idempotency_key=key, run_id=run_id)
    log("payment", f"Paid {inv.currency} {inv.total:,.2f} to {inv.vendor} (key {key})")
    return {"status": "success", "amount": inv.total, "currency": inv.currency, "idempotency_key": key}


def reject(inv: Invoice, decision: Decision, log) -> dict:
    log("payment", f"Not paid. Reason logged: {decision.reasoning}")
    return {"status": "not_paid", "reason": decision.reasoning}
