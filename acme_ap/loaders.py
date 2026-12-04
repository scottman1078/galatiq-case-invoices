"""Turn any supported file into text, and map structured formats (JSON / CSV / XML) straight to an Invoice.

Structured formats are mapped in code: no reason to pay a model to read a field that is already labelled.
Free text and PDFs go to the extraction agent.
"""

from __future__ import annotations

import csv
import io
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

from .normalize import iso_or_raw, money
from .schemas import Invoice, LineItem

SUPPORTED = {".txt", ".pdf", ".json", ".csv", ".xml", ".eml"}


@dataclass
class Document:
    path: Path
    text: str
    structured: Invoice | None  # set when the format is machine-readable


def load(path: str | Path) -> Document:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")
    if ext == ".pdf":
        with pdfplumber.open(p) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        if not text.strip():
            raise ValueError("PDF has no text layer (scanned image). OCR is out of scope for this prototype.")
        return Document(p, text, None)
    text = p.read_text(encoding="utf-8", errors="replace")
    if ext == ".json":
        return Document(p, text, from_json(json.loads(text)))
    if ext == ".csv":
        return Document(p, text, from_csv(text))
    if ext == ".xml":
        return Document(p, text, from_xml(text))
    return Document(p, text, None)


def from_json(d: dict) -> Invoice:
    vendor = d.get("vendor")
    vendor_name, address = (vendor.get("name"), vendor.get("address")) if isinstance(vendor, dict) else (vendor, None)
    return Invoice(
        invoice_number=d.get("invoice_number"),
        revision=d.get("revision"),
        vendor=vendor_name or None,
        vendor_address=address,
        invoice_date=iso_or_raw(d.get("date")),
        due_date=iso_or_raw(d.get("due_date")),
        currency=d.get("currency") or "USD",
        line_items=[
            LineItem(item=li.get("item", ""), quantity=li.get("quantity", 0), unit_price=li.get("unit_price"),
                     amount=li.get("amount"), note=li.get("note"))
            for li in d.get("line_items", [])
        ],
        subtotal=money(d.get("subtotal")),
        tax_amount=money(d.get("tax_amount", d.get("tax"))),
        shipping=money(d.get("shipping")),
        total=money(d.get("total")),
        payment_terms=d.get("payment_terms") or None,
        notes=d.get("notes"),
    )


def from_csv(text: str) -> Invoice:
    rows = list(csv.reader(io.StringIO(text.strip())))
    header = [h.strip().lower() for h in rows[0]]
    if header == ["field", "value"]:
        return _from_key_value_csv(rows[1:])
    return _from_table_csv(header, rows[1:])


def _from_key_value_csv(rows: list[list[str]]) -> Invoice:
    """field,value pairs where item/quantity/unit_price repeat once per line."""
    fields: dict[str, str] = {}
    items: list[LineItem] = []
    current: dict[str, str] = {}
    for key, value in ((r[0].strip(), r[1].strip()) for r in rows if len(r) >= 2):
        if key == "item":
            current = {"item": value}
        elif key in ("quantity", "unit_price") and current:
            current[key] = value
            if "quantity" in current and "unit_price" in current:
                items.append(LineItem(item=current["item"], quantity=float(current["quantity"]),
                                      unit_price=money(current["unit_price"])))
                current = {}
        else:
            fields[key] = value
    return Invoice(
        invoice_number=fields.get("invoice_number"), vendor=fields.get("vendor") or None,
        invoice_date=iso_or_raw(fields.get("date")), due_date=iso_or_raw(fields.get("due_date")),
        currency=fields.get("currency") or "USD", line_items=items, subtotal=money(fields.get("subtotal")), tax_amount=money(fields.get("tax")),
        total=money(fields.get("total")), payment_terms=fields.get("payment_terms"),
    )


def _from_table_csv(header: list[str], rows: list[list[str]]) -> Invoice:
    """One row per line item, followed by label rows like ',,,,,,Total:,15525.00'."""
    col = {name: i for i, name in enumerate(header)}
    items, totals, first = [], {}, None
    for r in rows:
        if r and r[col["invoice number"]].strip():
            first = first or r
            items.append(LineItem(item=r[col["item"]], quantity=float(r[col["qty"]]),
                                  unit_price=money(r[col["unit price"]]), amount=money(r[col["line total"]])))
        else:
            cells = [c.strip() for c in r if c.strip()]
            if len(cells) == 2:
                totals[cells[0].lower()] = money(cells[1])
    if first is None:
        raise ValueError("CSV has no line-item rows")
    tax = next((v for k, v in totals.items() if k.startswith("tax")), None)
    return Invoice(
        invoice_number=first[col["invoice number"]], vendor=first[col["vendor"]] or None,
        invoice_date=iso_or_raw(first[col["date"]]), due_date=iso_or_raw(first[col["due date"]]),
        currency=first[col["currency"]].strip() if "currency" in col else "USD", line_items=items, subtotal=totals.get("subtotal:"), tax_amount=tax, total=totals.get("total:"),
    )


def from_xml(text: str) -> Invoice:
    root = ET.fromstring(text)

    def t(path: str) -> str | None:
        el = root.find(path)
        return el.text.strip() if el is not None and el.text else None

    return Invoice(
        invoice_number=t("header/invoice_number"), vendor=t("header/vendor"),
        invoice_date=iso_or_raw(t("header/date")), due_date=iso_or_raw(t("header/due_date")),
        currency=t("header/currency") or "USD",
        line_items=[
            LineItem(item=it.findtext("name", ""), quantity=float(it.findtext("quantity", "0")),
                     unit_price=money(it.findtext("unit_price")))
            for it in root.findall("line_items/item")
        ],
        subtotal=money(t("totals/subtotal")), tax_amount=money(t("totals/tax_amount")),
        total=money(t("totals/total")), payment_terms=t("payment_terms"),
    )
