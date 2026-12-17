"""Approval policy. One place, so Finance can read it and the agents cite it by ID."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("ACME_DB", ROOT / "inventory.db"))
LOG_PATH = Path(os.environ.get("ACME_LOG", ROOT / "logs/acme_ap.jsonl"))  # one JSON object per agent step

VP_THRESHOLD = 10_000.00          # P2: above this, the VP agent's decision must survive a stricter critique
NEAR_THRESHOLD_BAND = 0.95        # P6: totals between 95% and 100% of the threshold get a second look
MONEY_TOLERANCE = 0.01            # arithmetic must reconcile to the cent
PRICE_VARIANCE_REVIEW = 0.05      # P5: charging >5% over catalog price needs review
MAX_EXTRACTION_RETRIES = 2        # self-correction passes on extraction
MAX_CRITIQUE_ROUNDS = 2           # VP <-> blind auditor rounds before escalating to a human
BASE_CURRENCY = "USD"

POLICY = {
    "P1": "Never pay an invoice with a blocking finding (unknown or zero-stock item, quantity over stock, "
          "non-positive quantity or total, missing vendor or invoice number, totals that do not reconcile, "
          "or an exact duplicate of a paid invoice).",
    "P2": f"Invoices over ${VP_THRESHOLD:,.0f} need VP-level scrutiny: the decision must cite every finding "
          "and pass an independent critique.",
    "P3": "Pressure tactics (urgent language, wire-only, 'pay immediately') and vendors not in the vendor "
          "master are fraud signals; never approve on them alone, escalate or reject.",
    "P4": "A revision or re-send of an invoice number we already paid goes to a person; never pay twice.",
    "P5": "Unit prices more than 5% above catalog, non-USD currency, and impossible dates need review.",
    "P6": "Totals just under the approval threshold get the same scrutiny as totals over it.",
    "P7": "When in doubt, escalate to a person. We would rather send nothing than send the wrong payment.",
}


def policy_text() -> str:
    return "\n".join(f"{k}: {v}" for k, v in POLICY.items())
