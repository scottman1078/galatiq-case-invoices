"""The workflow as a LangGraph state machine.

    ingest ──> validate ──> approve ──┬─> pay ──────> END
       │                              ├─> reject ───> END
       └─(unreadable)─> END           └─> review ───> END   (human queue; resolve_review() pays later)
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import db
from .agents import approval, ingestion, payment, validation
from .loaders import load
from .config import BASE_CURRENCY, LOG_PATH
from .schemas import Decision, Invoice, Issue, RunResult, Severity, Status, TraceEvent


class State(TypedDict, total=False):
    path: str
    doc: Any
    invoice: Invoice
    issues: list[Issue]
    decision: Decision
    rounds: int
    payment: dict
    status: Status


class Recorder:
    """Structured trace: every agent step, with timing. Printed live and stored with the run."""

    def __init__(self, run_id: str, echo):
        self.run_id, self.echo, self.events = run_id, echo, []
        self._t = time.perf_counter()

    def __call__(self, stage: str, message: str, data: dict | None = None) -> None:
        now = time.perf_counter()
        ev = TraceEvent(stage=stage, message=message, ms=int((now - self._t) * 1000), data=data)
        self._t = now
        self.events.append(ev)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a") as f:
            f.write(json.dumps({"ts": db.now(), "run_id": self.run_id, **ev.model_dump()}, default=str) + "\n")
        if self.echo:
            self.echo(ev)


def build(conn: sqlite3.Connection, llm, log: Recorder):
    run_id = log.run_id

    def ingest_node(state: State) -> State:
        try:
            doc = load(state["path"])
            inv, issues = ingestion.ingest(doc, llm, log)
        except Exception as exc:  # unreadable file: stop here, record why, nothing gets paid
            log("ingestion", f"Could not read {Path(state['path']).name}: {type(exc).__name__}: {exc}")
            return {"status": Status.failed, "issues": [Issue(code="unreadable", severity=Severity.block,
                                                                message=str(exc), source="extraction")]}
        log("ingestion", f"{inv.invoice_number or '?'} from {inv.vendor or '?'}: "
                         f"{len(inv.line_items)} lines, {inv.currency} {inv.total}", inv.model_dump())
        return {"doc": doc, "invoice": inv, "issues": issues}

    def validate_node(state: State) -> State:
        inv, doc = state["invoice"], state["doc"]
        found = validation.validate(inv, doc.text, conn)
        found += validation.risk_review(inv, doc.text, found, llm, log)
        issues = state.get("issues", []) + found
        counts = {s.value: sum(i.severity == s for i in issues) for s in Severity}
        log("validation", f"{counts['block']} blocking, {counts['review']} review, {counts['info']} info",
            {"issues": [i.model_dump() for i in issues]})
        return {"issues": issues}

    def approve_node(state: State) -> State:
        decision, rounds = approval.approve(state["invoice"], state["issues"], conn, llm, log)
        return {"decision": decision, "rounds": rounds}

    def pay_node(state: State) -> State:
        return {"payment": payment.pay(state["invoice"], run_id, conn, log), "status": Status.paid}

    def reject_node(state: State) -> State:
        return {"payment": payment.reject(state["invoice"], state["decision"], log), "status": Status.rejected}

    def review_node(state: State) -> State:
        log("review", "Queued for a person. Resolve in the UI or: python main.py --resolve "
                      f"{run_id} --action approve|reject")
        return {"status": Status.needs_review}

    g = StateGraph(State)
    for name, fn in [("ingest", ingest_node), ("validate", validate_node), ("approve", approve_node),
                     ("pay", pay_node), ("reject", reject_node), ("review", review_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", lambda s: END if s.get("status") == Status.failed else "validate")
    g.add_edge("validate", "approve")
    g.add_conditional_edges("approve", lambda s: {"approve": "pay", "reject": "reject",
                                                  "escalate": "review"}[s["decision"].action])
    for terminal in ("pay", "reject", "review"):
        g.add_edge(terminal, END)
    return g.compile()


def process(path: str, conn: sqlite3.Connection, llm, echo=None) -> RunResult:
    run_id = uuid.uuid4().hex[:10]
    log = Recorder(run_id, echo)
    started = time.perf_counter()
    calls_before = llm.usage.calls if llm else 0
    state = build(conn, llm, log).invoke({"path": path})
    result = RunResult(
        run_id=run_id, source_file=str(path), status=state["status"], invoice=state.get("invoice"),
        issues=state.get("issues", []), decision=state.get("decision"), critique_rounds=state.get("rounds", 0),
        payment=state.get("payment"), trace=log.events, model=llm.name if llm else "offline",
        llm_calls=(llm.usage.calls - calls_before) if llm else 0,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )
    with conn:
        db.save_run(conn, result)
    return result


def resolve_review(run_id: str, action: str, note: str, conn: sqlite3.Connection) -> RunResult:
    """Human-in-the-loop: a person approves or rejects an escalated invoice."""
    if action not in ("approve", "reject"):
        raise ValueError(f"Unknown action '{action}'. Use approve or reject.")
    data = db.get_run(conn, run_id)
    if data is None:
        raise ValueError(f"No run {run_id}")
    result = RunResult.model_validate(data)
    if result.status != Status.needs_review:
        raise ValueError(f"Run {run_id} is {result.status.value}, not waiting for review")
    inv = result.invoice
    amount = inv.total
    if action == "approve":
        if any(i.severity == Severity.block for i in result.issues):
            raise ValueError("Blocking findings cannot be approved by override; reject and request a corrected invoice")
        if inv.currency != BASE_CURRENCY:
            raise ValueError(f"The payment API is {BASE_CURRENCY}-only. Settle this {inv.currency} invoice through "
                             "treasury, then reject it here with a note so it leaves the queue")
        already = sum(p["amount"] for p in db.payments_for(conn, inv.invoice_number, inv.vendor))
        amount = round(inv.total - already, 2)
        if amount <= 0:
            raise ValueError(f"{inv.invoice_number} is already paid {already:,.2f}; nothing further is owed")
    log = Recorder(run_id, None)
    log("review", f"Person decided: {action}. {note}".strip())
    decision = Decision(action="approve" if action == "approve" else "reject", reasoning=note or "Decided by reviewer",
                        policy_rules=["P7"])
    with conn:
        if action == "approve":
            result.payment, result.status = payment.pay(inv, run_id, conn, log, amount=amount), Status.paid
        else:
            result.payment, result.status = payment.reject(inv, decision, log), Status.rejected
        result.decision = decision
        result.trace += log.events
        db.save_run(conn, result)
    return result
