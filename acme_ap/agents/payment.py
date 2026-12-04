"""Payment agent: pays approved invoices at most once, logs rejections with their reasoning."""

from __future__ import annotations

import hashlib
import sqlite3

from .. import db
from ..config import BASE_CURRENCY
from ..schemas import Decision, Invoice


def mock_payment(vendor, amount):
    """The banking API from the case brief, unchanged."""
    print(f"Paid {amount} to {vendor}")
    return {"status": "success"}


def idempotency_key(inv: Invoice, amount: float) -> str:
    raw = f"{inv.invoice_number}|{(inv.vendor or '').lower()}|{amount:.2f}|{inv.currency}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def pay(inv: Invoice, run_id: str, conn: sqlite3.Connection, log, amount: float | None = None) -> dict:
    """Claim the idempotency key in the ledger, then call the bank, then mark the claim sent.
    If the process dies after the bank call, the claim stays 'pending' and is never re-sent: at most once,
    with pending rows left for a person to reconcile against the bank statement."""
    amount = inv.total if amount is None else amount
    if inv.currency != BASE_CURRENCY:
        raise ValueError(f"The payment API is {BASE_CURRENCY}-only; a {inv.currency} invoice needs treasury to settle it")
    key = idempotency_key(inv, amount)
    try:
        db.claim_payment(conn, invoice_key=inv.invoice_number, vendor=inv.vendor, amount=amount,
                         currency=inv.currency, idempotency_key=key, run_id=run_id)
    except sqlite3.IntegrityError:
        log("payment", f"Idempotency key {key} already claimed; payment NOT sent again")
        return {"status": "skipped_duplicate", "idempotency_key": key}
    response = mock_payment(inv.vendor, amount)
    if response.get("status") != "success":
        db.set_payment_status(conn, key, "failed")
        raise RuntimeError(f"Payment API returned {response}")
    db.set_payment_status(conn, key, "sent")
    log("payment", f"Paid {inv.currency} {amount:,.2f} to {inv.vendor} (key {key})")
    return {"status": "success", "amount": amount, "currency": inv.currency, "idempotency_key": key}


def reject(inv: Invoice, decision: Decision, log) -> dict:
    log("payment", f"Not paid. Reason logged for the vendor: {decision.reasoning}")
    return {"status": "not_paid", "reason": decision.reasoning}
