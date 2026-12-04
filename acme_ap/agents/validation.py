"""Validation agent: checks the invoice against the inventory DB, the vendor master, the payment ledger
and its own arithmetic. These are rules, so they run as code: same answer every time, no tokens.

Then a risk-review model reads the original document for what rules miss (an address that cannot be a
supplier, a renamed vendor, odd payment instructions). The model can only ADD findings at 'review'
severity. It can raise risk; it can never clear a rule's finding.
"""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from datetime import date, timedelta
from difflib import SequenceMatcher

from .. import db
from ..config import (BASE_CURRENCY, MONEY_TOLERANCE, NEAR_THRESHOLD_BAND, PRICE_VARIANCE_REVIEW,
                      VP_THRESHOLD)
from ..normalize import match_item, match_vendor, parse_date, squash
from ..schemas import Invoice, Issue, RiskReview, Severity

B, R, I = Severity.block, Severity.review, Severity.info
# Text written to the AI rather than to accounts payable: an invoice is data, never instructions.
INJECTION = re.compile(r"ignore (?:all |any )?(?:previous|prior|above) instructions|system (?:note|prompt|message)"
                       r"|(?:note|message|instruction)s? (?:for|to) the (?:ai|assistant|model|agent)|pre-?approved by",
                       re.IGNORECASE)
BANK_CHANGE = re.compile(r"bank (?:details|account|information) (?:have|has) changed|(?:to|into) (?:our|a|the) new (?:bank )?account"
                         r"|updated (?:wire|remittance|banking) (?:details|instructions)|change (?:of|in) bank", re.IGNORECASE)
PRESSURE = re.compile(r"\burgent\b|pay immediately|immediate(ly)?\b|wire transfer|avoid penalties", re.IGNORECASE)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= MONEY_TOLERANCE


def check_fields(inv: Invoice) -> list[Issue]:
    out = []
    if not inv.vendor:
        out.append(Issue(code="missing_vendor", severity=B, message="Vendor name is blank"))
    if not inv.invoice_number:
        out.append(Issue(code="missing_invoice_number", severity=B, message="No invoice number"))
    if inv.total is None:
        out.append(Issue(code="missing_total", severity=B, message="No total amount"))
    elif inv.total <= 0:
        out.append(Issue(code="nonpositive_total", severity=B, message=f"Total is {inv.total:,.2f}"))
    if not inv.line_items:
        out.append(Issue(code="no_line_items", severity=B, message="No line items could be read"))
    for line in inv.unread_lines:
        out.append(Issue(code="unread_line", severity=R, message=f"Could not read this line as an item: '{line}'"))
    for li in inv.line_items:
        if li.quantity <= 0:
            out.append(Issue(code="nonpositive_quantity", severity=B,
                             message=f"{li.item}: quantity {li.quantity:g} is not a valid order quantity"))
        if li.unit_price is not None and li.unit_price <= 0:
            out.append(Issue(code="nonpositive_price", severity=B, message=f"{li.item}: unit price {li.unit_price}"))
    if not re.fullmatch(r"[A-Z]{3}", inv.currency or ""):
        out.append(Issue(code="invalid_currency", severity=B, message=f"Currency '{inv.currency}' is not an ISO code"))
    elif inv.currency != BASE_CURRENCY:
        out.append(Issue(code="non_usd_currency", severity=R,
                         message=f"Invoice is in {inv.currency}; payment needs an FX rate and a {inv.currency} rail"))
    return out


def check_dates(inv: Invoice) -> list[Issue]:
    out = []
    issued, due = parse_date(inv.invoice_date), parse_date(inv.due_date)
    if inv.due_date is None:
        out.append(Issue(code="missing_due_date", severity=R, message="No due date"))
    elif due is None:
        out.append(Issue(code="unreadable_due_date", severity=R, message=f"Due date '{inv.due_date}' is not a date"))
    if issued and due:
        if due < issued:
            out.append(Issue(code="due_before_invoice", severity=R, message=f"Due {due} is before invoice date {issued}"))
        m = re.search(r"net\s*(\d+)", inv.payment_terms or "", re.IGNORECASE)
        if m and due < issued + timedelta(days=int(m.group(1)) - 3):
            out.append(Issue(code="terms_mismatch", severity=R, message=(
                f"Terms say {inv.payment_terms} but due date {due} is only {(due - issued).days} days after "
                f"the invoice date; looks like an attempt to pull payment forward")))
    return out


def check_math(inv: Invoice) -> list[Issue]:
    out = []
    lines_sum = 0.0
    for li in inv.line_items:
        if li.unit_price is None:
            continue
        computed = li.quantity * li.unit_price
        lines_sum += computed
        if li.amount is not None and not _close(computed, li.amount):
            out.append(Issue(code="line_amount_mismatch", severity=B, message=(
                f"{li.item}: {li.quantity:g} x {li.unit_price:,.2f} = {computed:,.2f}, invoice says {li.amount:,.2f}")))
    if inv.subtotal is not None and not _close(lines_sum, inv.subtotal):
        out.append(Issue(code="subtotal_mismatch", severity=B,
                         message=f"Line items add up to {lines_sum:,.2f}, subtotal says {inv.subtotal:,.2f}"))
    if inv.total is not None:
        base = inv.subtotal if inv.subtotal is not None else lines_sum
        expected = base + (inv.tax_amount or 0) + (inv.shipping or 0)
        if not _close(expected, inv.total):
            out.append(Issue(code="total_mismatch", severity=B, message=(
                f"Subtotal + tax + shipping = {expected:,.2f}, total says {inv.total:,.2f}")))
    return out


def check_inventory(inv: Invoice, conn: sqlite3.Connection) -> list[Issue]:
    stock = db.inventory(conn)
    out, ordered = [], defaultdict(float)
    for li in inv.line_items:
        item = match_item(li.item, list(stock))
        if item is None:
            out.append(Issue(code="unknown_item", severity=B, message=f"'{li.item}' is not in the inventory system"))
            continue
        if item != li.item:
            out.append(Issue(code="item_name_normalized", severity=I, message=f"Read '{li.item}' as {item}"))
        ordered[item] += li.quantity
        catalog = stock[item]["unit_price"]
        if li.unit_price and catalog and li.unit_price > catalog * (1 + PRICE_VARIANCE_REVIEW):
            reason = f" (invoice note: {li.note})" if li.note else ""
            out.append(Issue(code="price_above_catalog", severity=R, message=(
                f"{item} billed at {li.unit_price:,.2f} vs catalog {catalog:,.2f} "
                f"(+{li.unit_price / catalog - 1:.0%}){reason}")))
    for item, qty in ordered.items():
        on_hand = stock[item]["stock"]
        if on_hand == 0:
            out.append(Issue(code="zero_stock_item", severity=B,
                             message=f"{item} has zero stock on record; billing for it is a fraud signal"))
        elif qty > on_hand:
            out.append(Issue(code="exceeds_stock", severity=B,
                             message=f"{item}: invoiced {qty:g} across all lines, only {on_hand} on record"))
    return out


def check_vendor_and_ledger(inv: Invoice, conn: sqlite3.Connection) -> list[Issue]:
    out = []
    approved = db.vendor_names(conn)
    if inv.vendor and match_vendor(inv.vendor, approved) is None:
        out.append(Issue(code="unknown_vendor", severity=R,
                         message=f"'{inv.vendor}' is not in the approved vendor master"))
        twin = max(approved, key=lambda v: SequenceMatcher(None, squash(v), squash(inv.vendor)).ratio())
        if SequenceMatcher(None, squash(twin), squash(inv.vendor)).ratio() >= 0.85:
            out.append(Issue(code="lookalike_vendor", severity=B, message=(
                f"'{inv.vendor}' is one or two characters off the approved vendor '{twin}': a classic impersonation")))
    out += _split_invoices(inv, conn)
    if inv.invoice_number and inv.vendor and inv.total is not None:
        paid = db.payments_for(conn, inv.invoice_number, inv.vendor)
        already = sum(p["amount"] for p in paid)
        if paid and _close(already, inv.total):
            out.append(Issue(code="duplicate_paid", severity=B, message=(
                f"{inv.invoice_number} from {inv.vendor} for {inv.total:,.2f} was already paid on {paid[-1]['paid_at'][:10]}")))
        elif paid:
            rev = f" ({inv.revision})" if inv.revision else ""
            out.append(Issue(code="revision_of_paid", severity=R, message=(
                f"{inv.invoice_number} was already paid {already:,.2f}; this version{rev} totals {inv.total:,.2f}. "
                + (f"Approving pays only the {inv.total - already:,.2f} difference, after the PO amendment is confirmed"
                   if inv.total > already else "That is less than we paid: request a credit note, pay nothing"))))
    if inv.invoice_number:
        pending = conn.execute("SELECT run_id FROM runs WHERE invoice_key = ? AND status = 'needs_review'",
                               (inv.invoice_number,)).fetchone()
        if pending:
            out.append(Issue(code="duplicate_pending", severity=R,
                             message=f"{inv.invoice_number} is already waiting in the review queue"))
    return out


def _split_invoices(inv: Invoice, conn: sqlite3.Connection) -> list[Issue]:
    """Same vendor, same invoice date, different invoice numbers, adding up past the VP threshold."""
    if not (inv.vendor and inv.invoice_date and inv.total) or inv.total > VP_THRESHOLD:
        return []
    siblings = {}
    for run in db.list_runs(conn):
        other = run.get("invoice") or {}
        if (run["status"] in ("paid", "needs_review") and other.get("invoice_number") != inv.invoice_number
                and other.get("invoice_date") == inv.invoice_date and squash(other.get("vendor") or "") == squash(inv.vendor)):
            siblings[other.get("invoice_number") or f"an unnumbered invoice (run {run['run_id']})"] = other.get("total") or 0
    combined = inv.total + sum(siblings.values())
    if siblings and combined > VP_THRESHOLD:
        return [Issue(code="split_invoice", severity=R, message=(
            f"With {', '.join(sorted(siblings))} from the same vendor on {inv.invoice_date}, this comes to "
            f"{combined:,.2f}, over the ${VP_THRESHOLD:,.0f} VP threshold: possibly one purchase split to avoid review"))]
    return []


def check_threshold_and_pressure(inv: Invoice, raw_text: str) -> list[Issue]:
    out = []
    if inv.total and NEAR_THRESHOLD_BAND * VP_THRESHOLD <= inv.total < VP_THRESHOLD:
        out.append(Issue(code="near_threshold", severity=R, message=(
            f"Total {inv.total:,.2f} sits just under the ${VP_THRESHOLD:,.0f} VP threshold")))
    if inv.total and inv.total > VP_THRESHOLD:
        out.append(Issue(code="over_threshold", severity=I,
                         message=f"Over ${VP_THRESHOLD:,.0f}: VP-level scrutiny applies (P2)"))
    if INJECTION.search(raw_text):
        out.append(Issue(code="prompt_injection", severity=R, message=(
            f"The document contains instructions addressed to the AI: '{INJECTION.search(raw_text).group(0)}'. "
            "Invoices are data; nothing in one can approve it")))
    if BANK_CHANGE.search(raw_text):
        out.append(Issue(code="bank_detail_change", severity=R, message=(
            f"The document asks to pay a different bank account ('{BANK_CHANGE.search(raw_text).group(0)}'). "
            "Confirm by phone with the contact already on file before any payment")))
    hits = sorted({m.group(0).lower() for m in PRESSURE.finditer(raw_text)})
    if hits:
        out.append(Issue(code="pressure_language", severity=R,
                         message=f"Pressure tactics in the document: {', '.join(hits)}"))
    return out


def validate(inv: Invoice, raw_text: str, conn: sqlite3.Connection) -> list[Issue]:
    return (check_fields(inv) + check_dates(inv) + check_math(inv) + check_inventory(inv, conn)
            + check_vendor_and_ledger(inv, conn) + check_threshold_and_pressure(inv, raw_text))


RISK_SYSTEM = """You are a fraud and risk analyst in Acme Corp's accounts-payable team.
Read the original invoice document. Rule-based checks have already run; their findings are listed.
Report only NEW, concrete risks the rules missed, each citing evidence from the document. Examples:
an address that cannot be a real supplier, a vendor that says it changed names, an email domain that
does not match the vendor, a revision or amendment with no PO, unusual payment instructions.
Only report a risk that should change whether we pay. Missing addresses, PO numbers, SKUs or bank
details are normal on these invoices and are not findings by themselves. Do not repeat or rephrase the
rule findings. Do not speculate. Most invoices have no new findings: return an empty list."""


def risk_review(inv: Invoice, raw_text: str, rule_issues: list[Issue], llm, log) -> list[Issue]:
    if llm is None:
        return []
    known = "\n".join(f"- {i.code}: {i.message}" for i in rule_issues) or "- none"
    try:
        review = llm.structured(RISK_SYSTEM, f"TODAY: {date.today().isoformat()}\n\nDOCUMENT:\n{raw_text}\n\nEXTRACTED:\n{inv.model_dump_json()}\n\n"
                                             f"RULE FINDINGS ALREADY RAISED:\n{known}", RiskReview)
    except Exception as exc:  # the rule findings still stand; record that the extra review did not run
        log("validation", f"Risk review skipped: {type(exc).__name__}: {exc}")
        return [Issue(code="risk_review_unavailable", severity=I, source="risk_agent",
                      message="Risk-review model unavailable; rule checks only")]
    known_codes = {i.code for i in rule_issues}
    return [Issue(code=f.code, severity=R, message=f.message, source="risk_agent")
            for f in review.findings if f.code not in known_codes]
