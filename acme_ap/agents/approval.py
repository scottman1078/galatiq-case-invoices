"""Approval: a VP agent decides, a critic agent checks the decision, and code enforces the hard limits.

  1. VP agent (tool use): reads the findings, can look things up in the inventory, vendor history and
     ledger, then submits approve / reject / escalate with reasoning that cites policy rules.
  2. Critic agent (reflection): independently checks that decision against the policy and the evidence.
     If it disagrees, its objections go back to the VP agent for a revised decision. Runs whenever
     there is risk (any finding, or a total near/over the VP threshold). Clean small invoices skip it.
  3. Guardrails (code): the model can never approve a blocked invoice or a fraud signal, however
     persuasive its reasoning. Overrides are logged.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date

from .. import db
from ..config import MAX_CRITIQUE_ROUNDS, NEAR_THRESHOLD_BAND, VP_THRESHOLD, policy_text
from ..llm import Tool
from ..normalize import match_item, match_vendor
from ..schemas import Critique, Decision, Invoice, Issue, Severity

# A model may weigh other review findings, but these always need a person (P3, P4, P7).
MUST_ESCALATE = {"unknown_vendor", "pressure_language", "revision_of_paid", "duplicate_pending",
                 "extraction_disagreement", "non_usd_currency", "prompt_injection", "bank_detail_change",
                 "split_invoice"}  # the payment rail is USD-only

VP_SYSTEM = f"""You are the VP of Finance's approval agent at Acme Corp. You decide whether an invoice is
paid. Use the tools to check anything you are unsure of. Then call `submit` once.

Policy:
{policy_text()}

Severity guide: 'block' findings mean the invoice cannot be paid as-is (reject, so the vendor sends a
corrected invoice). 'review' findings need judgment: approve only if the evidence explains them, otherwise
escalate to a person. Reject ONLY when there is a 'block' finding. 'info' findings need no action.
Dates before today are normal; the brief states today's date.
Your reasoning is read by the CFO and quoted to the vendor: specific, factual, 3-6 sentences."""

CRITIC_SYSTEM = f"""You are an independent internal-audit reviewer. Another agent made an invoice approval
decision. Check it against the policy and the evidence. Agree only if the action is what the policy
requires and the reasoning is accurate and complete. If you disagree, list specific problems.

Policy:
{policy_text()}"""


def _tools(conn: sqlite3.Connection) -> list[Tool]:
    def lookup_inventory(item: str) -> dict:
        stock = db.inventory(conn)
        match = match_item(item, list(stock))
        if match is None:
            return {"item": item, "found": False}
        row = stock[match]
        return {"item": match, "found": True, "stock": row["stock"], "catalog_unit_price": row["unit_price"]}

    def vendor_history(vendor: str) -> dict:
        return {"vendor": vendor, "approved_vendor": match_vendor(vendor, db.vendor_names(conn)) is not None,
                "payments": db.vendor_history(conn, vendor)}

    def ledger_lookup(invoice_number: str) -> dict:
        return {"invoice_number": invoice_number,
                "payments": [dict(r) for r in db.payments_for(conn, invoice_number)]}

    one_string = lambda name, desc: {"type": "object", "properties": {name: {"type": "string", "description": desc}},
                                     "required": [name]}
    return [
        Tool("lookup_inventory", "Stock on hand and catalog unit price for one item.",
             one_string("item", "Item name"), lookup_inventory),
        Tool("vendor_history", "Whether a vendor is approved, and every payment we have made to them.",
             one_string("vendor", "Vendor name"), vendor_history),
        Tool("ledger_lookup", "Payments already made against an invoice number.",
             one_string("invoice_number", "e.g. INV-1004"), ledger_lookup),
    ]


def _brief(inv: Invoice, issues: list[Issue]) -> str:
    findings = "\n".join(f"- [{i.severity.value}] {i.code}: {i.message}" for i in issues) or "- none"
    scrutiny = ("\nThis invoice is over the VP threshold: P2 applies, address every finding explicitly."
                if (inv.total or 0) > VP_THRESHOLD else "")
    # Models assume their training date is "now"; without this, a January 2026 invoice looks future-dated.
    return (f"TODAY: {date.today().isoformat()}\n\nINVOICE:\n{inv.model_dump_json(indent=1)}\n\n"
            f"FINDINGS:\n{findings}{scrutiny}")


def needs_critique(inv: Invoice, issues: list[Issue]) -> bool:
    return any(i.severity != Severity.info for i in issues) or (inv.total or 0) >= NEAR_THRESHOLD_BAND * VP_THRESHOLD


def rule_decision(issues: list[Issue]) -> Decision:
    """Offline mode, and the reference the guardrails enforce."""
    blocks = [i for i in issues if i.severity == Severity.block]
    reviews = [i for i in issues if i.severity == Severity.review]
    if blocks:
        return Decision(action="reject", policy_rules=["P1"], reasoning=(
            "Rejected under P1. " + " ".join(f"{i.message}." for i in blocks) +
            " Ask the vendor for a corrected invoice."))
    if reviews:
        return Decision(action="escalate", policy_rules=["P7"], reasoning=(
            "Needs a person: " + " ".join(f"{i.message}." for i in reviews)))
    return Decision(action="approve", policy_rules=[], reasoning=(
        "All checks passed: vendor approved, items in stock, arithmetic reconciles, no duplicate payment."))


def guardrail(decision: Decision, issues: list[Issue]) -> tuple[Decision, str | None]:
    if any(i.severity == Severity.block for i in issues) and decision.action != "reject":
        # A person cannot approve past a block either, so escalating one only parks it in the queue.
        fixed = rule_decision(issues)
        return (fixed.model_copy(update={"reasoning": fixed.reasoning + f" [Model said: {decision.reasoning}]"}),
                f"Model chose {decision.action} on an invoice with blocking findings; overridden to reject (P1)")
    if decision.action == "reject" and not any(i.severity == Severity.block for i in issues):
        # Turning a payable invoice away is a business decision about a supplier: a person makes it (P7).
        return (decision.model_copy(update={"action": "escalate", "policy_rules": ["P7"], "reasoning": decision.reasoning +
                                            " [Guardrail: no blocking finding, so a person decides instead of an auto-reject.]"}),
                "Model rejected an invoice with no blocking findings; overridden to escalate (P7)")
    if decision.action != "approve":
        return decision, None
    forced = sorted({i.code for i in issues} & MUST_ESCALATE)
    if forced:
        return (Decision(action="escalate", policy_rules=["P3", "P4", "P7"],
                         reasoning=decision.reasoning + f" [Guardrail: {', '.join(forced)} always needs a person.]"),
                f"Model approved despite {', '.join(forced)}; overridden to escalate")
    return decision, None


def approve(inv: Invoice, issues: list[Issue], conn: sqlite3.Connection, llm, log) -> tuple[Decision, int]:
    if llm is None:
        decision = rule_decision(issues)
        log("approval", f"Offline policy engine: {decision.action}")
        return decision, 0

    tools, brief = _tools(conn), _brief(inv, issues)
    seen = start = len(llm.usage.tool_calls)

    def evidence() -> str:
        calls = llm.usage.tool_calls[start:]
        return "\n".join(f"- {c['tool']}({json.dumps(c['args'])}) -> {json.dumps(c['result'], default=str)}"
                         for c in calls) or "- none"

    def log_tool_calls():
        nonlocal seen
        for call in llm.usage.tool_calls[seen:]:
            log("tool", f"{call['tool']}({', '.join(map(str, call['args'].values()))})", call)
        seen = len(llm.usage.tool_calls)

    try:
        decision = llm.tool_loop(VP_SYSTEM, brief, tools, Decision)
        log_tool_calls()
        log("approval", f"VP agent: {decision.action}. {decision.reasoning}")
        rounds = 0
        if needs_critique(inv, issues):
            for rounds in range(1, MAX_CRITIQUE_ROUNDS + 1):
                crit = llm.structured(CRITIC_SYSTEM, f"{brief}\n\nTOOL RESULTS THE VP AGENT SAW:\n{evidence()}"
                                      f"\n\nDECISION UNDER REVIEW:\n{decision.model_dump_json()}", Critique)
                if crit.agrees:
                    log("approval", f"Critic round {rounds}: agrees")
                    break
                log("approval", f"Critic round {rounds}: disagrees: " + " | ".join(crit.problems))
                if rounds == MAX_CRITIQUE_ROUNDS:
                    decision = Decision(action="escalate", policy_rules=["P7"], reasoning=(
                        f"VP agent and critic did not agree after {rounds} rounds. Last decision: "
                        f"{decision.action}. Critic's objections: " + " ".join(crit.problems)))
                    break
                decision = llm.tool_loop(VP_SYSTEM, brief + "\n\nAn auditor reviewed your previous decision ("
                                         f"{decision.action}) and objected:\n- " + "\n- ".join(crit.problems) +
                                         "\nReconsider and submit a revised decision.", tools, Decision)
                log_tool_calls()
                log("approval", f"VP agent revised: {decision.action}. {decision.reasoning}")
        else:
            log("approval", "No findings and under threshold: critique skipped")
    except Exception as exc:  # no model, no autonomous payment: fall back to the strict rule decision
        log("approval", f"Approval model failed ({type(exc).__name__}: {exc}); using rule decision")
        decision, rounds = rule_decision(issues), 0
        if decision.action == "approve":
            decision = Decision(action="escalate", policy_rules=["P7"],
                                reasoning="Approval model unavailable; a person confirms before any payment.")

    decision, override = guardrail(decision, issues)
    if override:
        log("guardrail", override)
    return decision, rounds
