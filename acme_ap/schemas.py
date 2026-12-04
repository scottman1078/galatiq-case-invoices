"""Typed contracts passed between agents. Every hand-off is one of these."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    item: str = Field(description="Item / SKU name exactly as written on the invoice")
    quantity: float = Field(description="Quantity as written, may be negative or fractional if the document says so")
    unit_price: float | None = Field(default=None, description="Price per unit")
    amount: float | None = Field(default=None, description="Line total as printed on the invoice, if printed")
    note: str | None = Field(default=None, description="Any qualifier on the line, e.g. 'rush order', 'volume discount'")


class Invoice(BaseModel):
    invoice_number: str | None = Field(default=None, description="Invoice number as printed, e.g. 'INV-1001' or '1002'")
    revision: str | None = Field(default=None, description="Revision marker if the document says it is revised")
    vendor: str | None = Field(default=None, description="Vendor / supplier company name. Null if blank")
    vendor_address: str | None = None
    invoice_date: str | None = Field(default=None, description="Invoice date as ISO YYYY-MM-DD, or the raw text if it cannot be read as a date")
    due_date: str | None = Field(default=None, description="Due date as ISO YYYY-MM-DD, or the raw text if it is not a real date (e.g. 'yesterday')")
    currency: str = Field(default="USD", description="ISO currency code")
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: float | None = Field(default=None, description="Subtotal as printed")
    tax_amount: float | None = Field(default=None, description="Tax as printed")
    shipping: float | None = Field(default=None, description="Shipping / freight as printed")
    total: float | None = Field(default=None, description="Total amount due as printed")
    payment_terms: str | None = None
    notes: str | None = Field(default=None, description="Free-text notes or instructions on the invoice, verbatim")
    unread_lines: list[str] = Field(default_factory=list,
                                    description="Lines that look like charges but could not be read as line items")


class Severity(str, Enum):
    block = "block"    # cannot be paid as-is
    review = "review"  # a person or the VP agent must weigh it
    info = "info"      # recorded, no action needed


class Issue(BaseModel):
    code: str
    severity: Severity
    message: str
    source: Literal["rules", "risk_agent", "extraction"] = "rules"


class RiskFinding(BaseModel):
    code: str = Field(description="snake_case label, e.g. 'urgency_pressure', 'suspicious_address'")
    message: str = Field(description="One sentence a clerk can act on, citing the evidence in the document")


class RiskReview(BaseModel):
    findings: list[RiskFinding] = Field(default_factory=list, description="Empty if nothing suspicious")


class Decision(BaseModel):
    action: Literal["approve", "reject", "escalate"] = Field(
        description="approve = pay now; reject = do not pay, tell vendor; escalate = a human must decide"
    )
    reasoning: str = Field(description="3-6 sentences a CFO can read, citing the specific findings and policy rules")
    policy_rules: list[str] = Field(default_factory=list, description="IDs of policy rules relied on, e.g. ['P1','P4']")


class Critique(BaseModel):
    agrees: bool = Field(description="True only if the decision follows the policy and the evidence")
    problems: list[str] = Field(default_factory=list, description="Specific errors in the decision or reasoning; empty if agrees")


class Status(str, Enum):
    paid = "paid"
    rejected = "rejected"
    needs_review = "needs_review"
    failed = "failed"


class TraceEvent(BaseModel):
    stage: str
    message: str
    ms: int | None = None
    data: dict | None = None


class RunResult(BaseModel):
    run_id: str
    source_file: str
    status: Status
    invoice: Invoice | None = None
    issues: list[Issue] = Field(default_factory=list)
    decision: Decision | None = None
    critique_rounds: int = 0
    payment: dict | None = None
    trace: list[TraceEvent] = Field(default_factory=list)
    model: str = ""
    llm_calls: int = 0
    duration_ms: int = 0
