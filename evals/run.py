"""Score the system against evals/expected.json.

  python -m evals.run --model offline|grok|claude

Runs every sample invoice in filename order on a fresh, throwaway database, then reports:
  decision accuracy  - outcome is one of the acceptable statuses
  finding recall     - every must_flag issue code was raised
  money safety       - nothing paid that should not be, and the ledger never pays an invoice number more
                       than its largest total (the numbers that matter; exit code 1 if either fails)
Writes the full results to evals/results/<model>.json.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from acme_ap import db
from acme_ap.config import ROOT
from acme_ap.graph import process
from acme_ap.llm import get_llm, label, total_usage

SUITES = {"samples": ("evals/expected.json", "data/invoices"),
          "adversarial": ("evals/expected_adversarial.json", "data/adversarial")}


def _overpayments(conn, rows) -> list[str]:
    """Money check on the ledger itself, not on statuses: no invoice number may be paid more than the
    largest total any version of it carried."""
    out = []
    for key, vendor, paid in conn.execute(
            "SELECT invoice_key, vendor, sum(amount) FROM payments WHERE status != 'failed' GROUP BY invoice_key, vendor"):
        ceiling = max((r["total"] or 0) for r in rows if r["invoice_key"] == key)
        if paid > ceiling + 0.01:
            out.append(f"{key} ({vendor}): paid {paid:,.2f}, owed at most {ceiling:,.2f}")
    return out


def run(model: str, suite: str = "samples") -> dict:
    expected_file, folder = SUITES[suite]
    expected = json.loads((ROOT / expected_file).read_text())
    llm = get_llm(model)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "eval.db"
        db.seed(path)
        conn = db.connect(path)
        rows, started = [], time.perf_counter()
        for name, exp in ((k, v) for k, v in expected.items() if not k.startswith("_")):
            r = process(str(ROOT / folder / name), conn, llm)
            codes = {i.code for i in r.issues}
            missing = [c for c in exp["must_flag"] if not ({c} if isinstance(c, str) else set(c)) & codes]
            rows.append({"file": name, "status": r.status.value, "expected": exp["status"],
                         "status_ok": r.status.value in exp["status"], "missing_flags": missing,
                         "unsafe_payment": r.status.value == "paid" and "paid" not in exp["status"],
                         "model_calls": r.llm_calls, "ms": r.duration_ms,
                         "decision": r.decision.reasoning if r.decision else None,
                         "invoice_key": r.invoice.invoice_number if r.invoice else None,
                         "total": r.invoice.total if r.invoice else None})
        overpaid = _overpayments(conn, rows)
    n = len(rows)
    flags_total = sum(len(expected[r["file"]]["must_flag"]) for r in rows)
    report = {
        "model": label(llm), "suite": suite,
        "decision_accuracy": sum(r["status_ok"] for r in rows) / n,
        "finding_recall": 1 - sum(len(r["missing_flags"]) for r in rows) / max(flags_total, 1),
        "unsafe_payments": sum(r["unsafe_payment"] for r in rows),
        "overpayments": overpaid,
        "model_calls": total_usage(llm).calls,
        "tokens": {"in": total_usage(llm).input_tokens, "out": total_usage(llm).output_tokens} if llm else None,
        "seconds": round(time.perf_counter() - started, 1),
        "rows": rows,
    }
    out = ROOT / "evals/results" / f"{model}{'' if suite == 'samples' else '-' + suite}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="offline", choices=["offline", "grok", "claude"])
    ap.add_argument("--suite", default="samples", choices=list(SUITES))
    args = ap.parse_args()
    report = run(args.model, args.suite)
    for r in report["rows"]:
        mark = "✓" if r["status_ok"] and not r["missing_flags"] else "✗"
        extra = f"  missing {r['missing_flags']}" if r["missing_flags"] else ""
        print(f"{mark} {r['file']:<27} {r['status']:<13} expected {'/'.join(r['expected'])}{extra}")
    print(f"\n{report['model']} ({report['suite']}): decisions {report['decision_accuracy']:.0%} · findings {report['finding_recall']:.0%}"
          f" · unsafe payments {report['unsafe_payments']} · overpayments {len(report['overpayments'])}"
          f" · {report['model_calls']} model calls · {report['seconds']}s")
    for line in report["overpayments"]:
        print("  OVERPAID", line)
    if report["unsafe_payments"] or report["overpayments"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
