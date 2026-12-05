"""Rule-based reader for free-text invoices.

Used in two places: as the whole extractor in offline mode, and as a cross-check on the model's
extraction (if the model and the rules disagree on the total, the extraction agent is asked to look again).
"""

from __future__ import annotations

import re

from .normalize import fix_ocr_digits, iso_or_raw, money
from .schemas import Invoice, LineItem

NUM = r"-?\$?\s?[\d,]+(?:\.\d+)?"

LABELS = {
    "invoice_number": r"(?:invoice\s*(?:number|no\.?|#)|inv\s*(?:no\.?|#)|invoice)\s*:?\s*#?\s*([A-Z]*[-\s]?\d+(?:-[A-Z0-9]+)*)",
    "vendor": r"^\s*(?:vendor|vndr|from)\s*:\s*([^@\n]+)$",
    "due_date": r"^\s*(?:due\s*(?:date|dt)?)\s*:\s*(.+)$",
    "invoice_date": r"^\s*(?:date|dt)\s*:\s*(.+)$",
    "payment_terms": r"^\s*(?:payment\s*terms|pymnt\s*terms|terms)\s*:\s*(.+)$",
    "notes": r"^\s*notes?\s*:\s*(.+)$",
    "currency": r"^\s*currency\s*:\s*([A-Za-z]{3})\b",
}
AMOUNTS = {
    "subtotal": r"sub\s*total\s*:?\s*(" + NUM + ")",
    "tax_amount": r"(?:sales\s*)?tax(?:\s*\([^)]*\))?\s*:?\s*(" + NUM + ")",
    "shipping": r"(?:shipping|freight)\s*:?\s*(" + NUM + ")",
    "total": r"(?<!sub)(?<!sub )(?:grand\s*)?(?:total(?:\s*amount)?|amt)\s*:?\s*(" + NUM + ")",
}
# "WidgetA    qty: 10    unit price: $250.00", "- SuperGizmo  x12  $400.00 each",
# "GadgetX  qty 20   @ $750 ea", "Widget A  12  $250  $3,000.00", "WidgetA (rush order)  4  $300.00  $1,200.00"
LINE = re.compile(
    r"^\s*-?\s*(?P<item>[A-Za-z][A-Za-z0-9 ]*?(?:\s*\([^)]*\))?)\s+"
    r"(?:qty:?\s*|x(?=\d))?(?P<qty>-?\d+(?:\.\d+)?)\s+"
    r"(?:unit\s*price:?\s*|@\s*)?(?P<price>-?\$?\s?-?[\d,]+(?:\.\d+)?)"
    r"(?:\s*(?:ea|each))?(?:\s+(?P<amount>\$?[\d,]+(?:\.\d+)?))?(?:\s+(?P<trail>[A-Za-z][A-Za-z ]*))?\s*$",
    re.IGNORECASE,
)
# PDFs flatten two columns onto one line ("Vendor: Atlas ...   Due: 2026-03-24"); split before each label.
SEGMENT = re.compile(r"(?<!due)\s+(?=(?:invoice|vendor|date|due(?:\s*date)?|terms)\s*:)", re.IGNORECASE)
# "Due Dt: 2026-01-30", "NOTES: Ref PO-20260115": a header label the parser knows. Only known labels count,
# so an item line with a colon ("Widget A: 10 x $250") is still flagged as unread.
LABEL_LINE = re.compile(r"^\s*(?:vendor|vndr|from|due(?:\s*(?:date|dt))?|dt|notes?|currency)\s*:", re.IGNORECASE)
SYMBOLS = {"€": "EUR", "£": "GBP"}
NOT_ITEMS = re.compile(r"total|tax|shipping|amount|terms|date|invoice|\binv\b|ext\b", re.IGNORECASE)


def parse_text(text: str) -> Invoice:
    lines = [fix_ocr_digits(line) for line in text.splitlines()]
    fields: dict[str, str] = {}
    segments = [seg for line in lines for seg in SEGMENT.split(line)]
    for line in segments:
        for key, pattern in LABELS.items():
            m = re.search(pattern, line, re.IGNORECASE)
            if m and key not in fields:
                fields[key] = m.group(1).strip()
                break
    body = "\n".join(lines)
    amounts = {}
    for key, pattern in AMOUNTS.items():
        found = re.findall(pattern, body, re.IGNORECASE)
        if found:
            amounts[key] = money(found[-1])  # the last match is the summary line, not a column header
    items, unread = [], []
    for line in lines:
        if NOT_ITEMS.search(line):
            continue
        m = LINE.match(line)
        if not m and re.match(r"^\s*-?\s*[A-Za-z]", line) and len(re.findall(r"\d", line)) >= 2 \
                and not LABEL_LINE.match(line):
            unread.append(line.strip())
        if m:
            note = re.search(r"\(([^)]*)\)", m["item"])
            note = note.group(1) if note else m["trail"]
            items.append(LineItem(
                item=re.sub(r"\s*\([^)]*\)", "", m["item"]).strip(),
                quantity=float(m["qty"]), unit_price=money(m["price"]),
                amount=money(m["amount"]) if m["amount"] else None,
                note=note,
            ))
    vendor = fields.get("vendor")
    currency = (fields.get("currency") or next((c for s, c in SYMBOLS.items() if s in text), "USD")).upper()
    return Invoice(
        invoice_number=fields.get("invoice_number"),
        vendor=vendor,
        invoice_date=iso_or_raw(fields.get("invoice_date")),
        due_date=iso_or_raw(fields.get("due_date")),
        line_items=items,
        payment_terms=fields.get("payment_terms"),
        notes=fields.get("notes"),
        currency=currency,
        unread_lines=unread,
        **amounts,
    )
