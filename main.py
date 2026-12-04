"""Acme Corp invoice processing.

  python main.py --invoice_path=data/invoices/invoice_1001.txt     one invoice
  python main.py --all                                              every file in data/invoices
  python main.py --serve                                            web UI on http://localhost:8000
  python main.py --resolve RUN_ID --action approve|reject --note "why"
Options: --model grok|claude|offline (default: grok if XAI_API_KEY is set, else claude if
ANTHROPIC_API_KEY is set, else offline), --reset (wipe payments and runs, reseed the DB), --json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from acme_ap import db
from acme_ap.config import DB_PATH, ROOT
from acme_ap.graph import process, resolve_review
from acme_ap.llm import get_llm
from acme_ap.loaders import SUPPORTED

COLORS = {"paid": "\033[32m", "rejected": "\033[31m", "needs_review": "\033[33m", "failed": "\033[35m"}
SEV = {"block": "\033[31m●\033[0m", "review": "\033[33m●\033[0m", "info": "\033[90m●\033[0m"}
RESET, DIM, BOLD = "\033[0m", "\033[90m", "\033[1m"


def default_model() -> str:
    if os.environ.get("XAI_API_KEY"):
        return "grok"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    return "offline"


def echo(ev) -> None:
    print(f"  {DIM}{ev.stage:<10}{RESET} {ev.message}  {DIM}{ev.ms}ms{RESET}")


def summary(r) -> None:
    color = COLORS[r.status.value]
    inv = r.invoice
    head = f"{inv.invoice_number} · {inv.vendor} · {inv.currency} {inv.total:,.2f}" if inv and inv.total is not None else r.source_file
    print(f"\n{BOLD}{color}{r.status.value.upper()}{RESET}  {head}")
    for i in r.issues:
        print(f"  {SEV[i.severity.value]} {i.code}: {i.message}")
    if r.decision:
        print(f"  {BOLD}Decision{RESET} ({r.decision.action}, {r.critique_rounds} critique rounds): {r.decision.reasoning}")
    print(f"  {DIM}run {r.run_id} · {r.model} · {r.llm_calls} model calls · {r.duration_ms} ms{RESET}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--invoice_path")
    ap.add_argument("--all", action="store_true", help="process every invoice in the suite's folder")
    ap.add_argument("--suite", choices=["samples", "adversarial"], default="samples",
                    help="with --all: the provided samples (data/invoices) or the added attacks (data/adversarial)")
    ap.add_argument("--model", choices=["grok", "claude", "offline"], default=None)
    ap.add_argument("--reset", action="store_true", help="clear payments and runs, reseed inventory and vendors")
    ap.add_argument("--json", action="store_true", help="print each result as JSON")
    ap.add_argument("--serve", action="store_true", help="start the web UI")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--resolve", metavar="RUN_ID")
    ap.add_argument("--action", choices=["approve", "reject"])
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    db.seed(DB_PATH, reset=args.reset)
    conn = db.connect(DB_PATH)

    if args.serve:
        from acme_ap.server import serve
        serve(args.port, args.model or default_model())
        return 0
    if args.resolve:
        if not args.action:
            ap.error("--resolve needs --action approve|reject")
        summary(resolve_review(args.resolve, args.action, args.note, conn))
        return 0

    folder = ROOT / ("data/invoices" if args.suite == "samples" else "data/adversarial")
    paths = (sorted(str(p) for p in folder.iterdir() if p.suffix in SUPPORTED)
             if args.all else [args.invoice_path] if args.invoice_path else [])
    if not paths:
        if args.reset:
            print("Database reset.")
            return 0
        ap.error("give --invoice_path, --all, --serve or --resolve")

    llm = get_llm(args.model or default_model())
    print(f"{DIM}Model: {llm.name if llm else 'offline (rule-based agents)'} · DB: {DB_PATH}{RESET}\n")
    results = []
    for path in paths:
        print(f"{BOLD}{Path(path).name}{RESET}")
        r = process(path, conn, llm, echo=None if args.json else echo)
        results.append(r)
        print(r.model_dump_json(indent=2)) if args.json else summary(r)

    if len(results) > 1 and not args.json:
        counts = {s: sum(r.status.value == s for r in results) for s in COLORS}
        paid = sum(r.payment["amount"] for r in results if r.payment and r.payment.get("status") == "success")
        print(f"{BOLD}Batch:{RESET} " + " · ".join(f"{COLORS[s]}{n} {s}{RESET}" for s, n in counts.items())
              + f" · paid ${paid:,.2f}")
        if llm:
            print(f"{DIM}{llm.usage.calls} model calls, {llm.usage.input_tokens:,} in / "
                  f"{llm.usage.output_tokens:,} out tokens{RESET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
