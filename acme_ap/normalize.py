"""Deterministic clean-up shared by every stage: money, dates, invoice numbers, item names."""

from __future__ import annotations

import re
from datetime import date, datetime

DATE_FORMATS = [
    "%Y-%m-%d", "%m/%d/%Y", "%b %d %Y", "%b %d, %Y", "%B %d %Y", "%B %d, %Y",
    "%d-%b-%Y", "%d-%B-%Y", "%d %b %Y", "%Y/%m/%d",
]


def fix_ocr_digits(text: str) -> str:
    """Letter O / l read in place of 0 / 1 inside numbers: '2O26' -> '2026', '3,500.O0' -> '3,500.00'."""
    text = re.sub(r"(?<=[\d,.])[Oo](?=[\d,.]|\b)", "0", text)
    text = re.sub(r"(?<=\d)[Oo]", "0", text)
    return re.sub(r"[Oo](?=\d)", "0", text)


def money(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = fix_ocr_digits(str(value)).strip()
    neg = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = re.sub(r"[^\d.]", "", s)
    if not s or s == ".":
        return None
    return -float(s) if neg else float(s)


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    s = fix_ocr_digits(str(value)).strip().rstrip(".")
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def iso_or_raw(value: str | None) -> str | None:
    d = parse_date(value)
    return d.isoformat() if d else (value.strip() if value else None)


def invoice_key(number: str | None) -> str | None:
    """'INV 1012', 'INV#1012', '1012', 'inv-1012' -> 'INV-1012'. 'INV-2025-001' stays 'INV-2025-001':
    only spacing, case and a bare number are normalised, so distinct invoices never collapse together."""
    if not number or not number.strip():
        return None
    key = re.sub(r"[\s#_]+", "-", fix_ocr_digits(number).strip().upper()).strip("-")
    key = re.sub(r"-{2,}", "-", key)
    return f"INV-{key}" if key.isdigit() else key


def squash(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def match_item(name: str, catalog: list[str]) -> str | None:
    """Match 'Widget A' or 'widgeta (rush order)' to 'WidgetA'. Exact after squashing, never fuzzy:
    a near-miss like 'WidgetC' must stay unknown."""
    base = squash(re.sub(r"\(.*?\)", "", name))
    for item in catalog:
        if squash(item) == base:
            return item
    return None


def match_vendor(name: str, vendors: list[str]) -> str | None:
    base = squash(re.sub(r"\(.*?\)", "", name))
    for v in vendors:
        if squash(v) == base:
            return v
    return None
