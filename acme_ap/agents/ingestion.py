"""Ingestion agent: any file in, one typed Invoice out.

Structured formats are mapped in code. Free text and PDFs go to the model, and the model's answer is
checked against an independent rule-based read of the same text. If the two disagree, the model is told
exactly where and reads again (self-correction), up to MAX_EXTRACTION_RETRIES times.
"""

from __future__ import annotations

from ..config import MAX_EXTRACTION_RETRIES
from ..loaders import Document
from ..normalize import invoice_key, iso_or_raw
from ..schemas import Invoice, Issue, Severity
from ..textparse import parse_text

SYSTEM = """You extract accounts-payable invoices into JSON for Acme Corp.

Rules:
- Copy values exactly as the document prints them. Never correct the vendor's arithmetic, never invent
  a value, never fill a missing field with a guess: use null. A wrong-but-printed total is evidence.
- Fix only obvious OCR damage inside numbers and dates (letter O for zero: '2O26' is 2026, '$3,500.O0' is 3500.00).
- Dates as YYYY-MM-DD. If a date field holds something that is not a date (e.g. 'yesterday'), keep that raw text.
- One line item per printed line, in order, even if the same item appears twice. Put qualifiers such as
  '(rush order)' or 'Volume discount' in `note`, and keep `item` as the bare item name.
- The vendor is the company billing us, not an email address and not 'Acme Corp'.
- If the document mentions a previous company name, a revision, urgency or payment instructions, copy that
  sentence into `notes`."""


def _disagreements(model: Invoice, rules: Invoice) -> list[str]:
    problems = []
    if rules.total is not None and model.total != rules.total:
        problems.append(f"total: you read {model.total}, but the printed total line says {rules.total}")
    if rules.line_items and len(model.line_items) != len(rules.line_items):
        problems.append(f"line items: you found {len(model.line_items)}, the document has "
                        f"{len(rules.line_items)} item lines")
    else:
        for i, (m, r) in enumerate(zip(model.line_items, rules.line_items), 1):
            if m.quantity != r.quantity or (r.unit_price is not None and m.unit_price != r.unit_price):
                problems.append(f"line {i} ({r.item}): you read qty {m.quantity} @ {m.unit_price}, "
                                f"the document shows qty {r.quantity} @ {r.unit_price}")
    if rules.vendor and not model.vendor:
        problems.append(f"vendor is missing but the document names '{rules.vendor}'")
    return problems


def _finish(inv: Invoice) -> Invoice:
    return inv.model_copy(update={
        "invoice_number": invoice_key(inv.invoice_number),
        "invoice_date": iso_or_raw(inv.invoice_date),
        "due_date": iso_or_raw(inv.due_date),
        "vendor": inv.vendor.strip() if inv.vendor and inv.vendor.strip() else None,
        "currency": (inv.currency or "USD").upper(),
    })


def ingest(doc: Document, llm, log) -> tuple[Invoice, list[Issue]]:
    if doc.structured is not None:
        log("ingestion", f"Mapped {doc.path.suffix} fields directly (structured format, no model call)")
        return _finish(doc.structured), []

    rules = parse_text(doc.text)
    if llm is None:
        log("ingestion", "Offline mode: read free text with the rule-based parser")
        return _finish(rules), []

    issues: list[Issue] = []
    try:
        inv = llm.structured(SYSTEM, doc.text, Invoice)
        log("ingestion", f"{llm.name} extracted {len(inv.line_items)} line items, total {inv.total}")
        for attempt in range(1, MAX_EXTRACTION_RETRIES + 1):
            problems = _disagreements(inv, rules)
            if not problems:
                break
            log("ingestion", f"Self-correction pass {attempt}: " + "; ".join(problems))
            inv = llm.structured(SYSTEM, (
                f"{doc.text}\n\n---\nYour previous extraction:\n{inv.model_dump_json()}\n\n"
                "A rule-based check of the same document disagrees:\n- " + "\n- ".join(problems) +
                "\nRe-read the document. Keep printed values exactly; the rule-based check can be wrong too."
            ), Invoice)
        else:
            if problems := _disagreements(inv, rules):
                issues.append(Issue(code="extraction_disagreement", severity=Severity.review, source="extraction",
                                    message="Model and rule-based read still disagree: " + "; ".join(problems)))
    except Exception as exc:  # model outage must not stop AP: degrade to the rule-based read and say so
        log("ingestion", f"{llm.name} failed ({type(exc).__name__}: {exc}); fell back to rule-based parser")
        inv = rules
        issues.append(Issue(code="model_unavailable", severity=Severity.info, source="extraction",
                            message=f"Extraction model unavailable, rule-based parser used ({type(exc).__name__})"))
    return _finish(inv), issues
