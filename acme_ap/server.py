"""Local web UI: an accounts-payable inbox on top of the same pipeline the CLI runs. Standard library only."""

from __future__ import annotations

import json
import queue
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from evals.run import SUITES as EVAL_SUITES

from . import db
from .config import DB_PATH, MAX_CRITIQUE_ROUNDS, NEAR_THRESHOLD_BAND, POLICY, PRICE_VARIANCE_REVIEW, ROOT, VP_THRESHOLD
from .graph import process, resolve_review
from .llm import available_models, get_llm
from .loaders import SUPPORTED, load

SUITES = {name: (ROOT / folder).resolve() for name, (_, folder) in EVAL_SUITES.items()}
UPLOADS = (ROOT / "uploads").resolve()
UI = ROOT / "ui/index.html"
MAX_UPLOAD = 5 * 1024 * 1024
LOOPBACK = {"localhost", "127.0.0.1"}  # the only names this server, bound to 127.0.0.1, is reached by
LOCK = threading.Lock()  # one invoice through the pipeline at a time: the ledger check must not race


class Models:
    """Every model this server has a key for, created on first use, chosen per request from the UI."""

    def __init__(self, default: str):
        self.available = available_models()
        if default not in self.available:
            raise ValueError(f"Model '{default}' is not available on this server (unknown name or no API key)")
        self.default = default
        self._cache: dict[str, object] = {}

    def get(self, name: str | None):
        name = name or self.default
        if name not in self.available:
            raise ValueError(f"Model '{name}' is not available on this server (no API key)")
        if name not in self._cache:
            self._cache[name] = get_llm(name)
        return self._cache[name]


def sample_path(ref: str) -> Path:
    """'adversarial/invoice_2001.txt' or 'invoice_1001.txt' -> a file inside one of the suite folders."""
    suite, _, name = ref.rpartition("/")
    folder = SUITES.get(suite or "samples")
    path = (folder / Path(name).name) if folder else None
    if path is None or not path.is_file():
        raise ValueError(f"No sample file {ref}")
    return path


def make_handler(models: Models):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal for pipeline output
            pass

        def _json(self, body, status=200):
            data = json.dumps(body, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> bytes:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_UPLOAD:
                raise ValueError("File larger than 5 MB")
            return self.rfile.read(length)

        def _stream(self, path: Path, llm) -> None:
            """Run one invoice and stream each agent step as a JSON line, then the result. The UI draws the
            pipeline live from these lines."""
            events: queue.Queue = queue.Queue()

            def work():
                try:
                    with LOCK:
                        conn = db.connect(DB_PATH)
                        result = process(str(path), conn, llm, echo=lambda ev: events.put({"event": ev.model_dump()}))
                    events.put({"result": result.model_dump(mode="json")})
                except Exception as exc:  # surface it to the page instead of a hung request
                    events.put({"error": f"{type(exc).__name__}: {exc}"})

            threading.Thread(target=work, daemon=True).start()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                item = events.get()
                self.wfile.write((json.dumps(item, default=str) + "\n").encode())
                self.wfile.flush()
                if "result" in item or "error" in item:
                    return

        def _refuse_foreign(self) -> bool:
            """A DNS-rebinding page reaches this server under its own host name, so the Host must be loopback;
            a cross-site request carries an Origin that differs from the Host."""
            host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
            if urlparse(f"//{host}").hostname not in LOOPBACK or (origin is not None and urlparse(origin).netloc != host):
                self._json({"error": "cross-origin request refused"}, 403)
                return True
            return False

        def do_GET(self):
            url = urlparse(self.path)
            if self._refuse_foreign():
                return
            conn = db.connect(DB_PATH)
            if url.path == "/":
                html = UI.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")  # always the current UI, never a stale copy
                self.end_headers()
                self.wfile.write(html)
            elif url.path == "/api/state":
                self._json({
                    "models": models.available, "default_model": models.default,
                    "suites": {name: sorted(p.name for p in folder.iterdir() if p.suffix in SUPPORTED)
                               for name, folder in SUITES.items()},
                    "runs": db.list_runs(conn),
                    "paid_total": db.paid_total(conn),
                    "notifications": db.notifications(conn),
                    "notification_kinds": list(db.NOTIFY.values()),
                })
            elif url.path == "/api/reference":
                self._json({
                    "policy": POLICY,
                    "thresholds": {"VP review above": VP_THRESHOLD, "Near-threshold band": NEAR_THRESHOLD_BAND,
                                   "Price over catalog": PRICE_VARIANCE_REVIEW, "Critique rounds": MAX_CRITIQUE_ROUNDS},
                    "inventory": [dict(r) for r in db.inventory(conn).values()],
                    "vendors": db.vendor_names(conn),
                })
            elif url.path == "/api/source":
                run = db.get_run(conn, parse_qs(url.query).get("run", [""])[0])
                path = Path(run["source_file"]).resolve() if run else None
                if (path is None or path.parent not in (*SUITES.values(), UPLOADS) or not path.is_file()
                        or path.suffix.lower() not in SUPPORTED):
                    self._json({"text": None})
                else:
                    doc = load(path)  # PDFs come back as the text layer the agents read
                    self._json({"text": doc.text[:20000], "pdf": path.suffix == ".pdf"})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            url = urlparse(self.path)
            # Browsers send Origin on every cross-site POST: refuse them, so another page cannot pay or reset.
            if self._refuse_foreign():
                return
            try:
                conn = db.connect(DB_PATH)
                if url.path == "/api/process":
                    body = json.loads(self._body())
                    self._stream(sample_path(body["file"]), models.get(body.get("model")))
                elif url.path == "/api/upload":
                    query = parse_qs(url.query)
                    name, llm = Path(query.get("name", [""])[0]).name, models.get(query.get("model", [None])[0])
                    if Path(name).suffix.lower() not in SUPPORTED or not re.fullmatch(r"[\w.\- ]{1,120}", name):
                        raise ValueError(f"Unsupported file name. Allowed types: {', '.join(sorted(SUPPORTED))}")
                    UPLOADS.mkdir(exist_ok=True)
                    stored = UPLOADS / f"{uuid.uuid4().hex[:8]}-{name}"  # never overwrite evidence of an earlier run
                    stored.write_bytes(self._body())
                    self._stream(stored, llm)
                elif url.path == "/api/resolve":
                    body = json.loads(self._body())
                    with LOCK:
                        r = resolve_review(body["run_id"], body["action"], body.get("note", ""), conn)
                    self._json(r.model_dump(mode="json"))
                elif url.path == "/api/notifications/read":
                    db.mark_read(conn, json.loads(self._body()).get("run_id"))
                    self._json({"ok": True})
                elif url.path == "/api/reset":
                    with LOCK:
                        db.seed(DB_PATH, reset=True)
                    self._json({"ok": True})
                else:
                    self._json({"error": "not found"}, 404)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._json({"error": str(exc)}, 400)

    return Handler


def serve(port: int, model: str) -> None:
    models = Models(model)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(models))
    print(f"Acme AP running on http://localhost:{port}  (models: {', '.join(models.available)}; "
          f"default {models.default})")
    server.serve_forever()
