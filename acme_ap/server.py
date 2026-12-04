"""Local web UI: an accounts-payable inbox on top of the same pipeline the CLI runs. Standard library only."""

from __future__ import annotations

import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import db
from .config import DB_PATH, ROOT
from .graph import process, resolve_review
from .llm import get_llm
from .loaders import SUPPORTED, load

INVOICES = (ROOT / "data/invoices").resolve()
UPLOADS = (ROOT / "uploads").resolve()
UI = ROOT / "ui/index.html"
MAX_UPLOAD = 5 * 1024 * 1024
LOCK = threading.Lock()  # one invoice through the pipeline at a time: the ledger check must not race


def make_handler(llm):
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

        def do_GET(self):
            url = urlparse(self.path)
            conn = db.connect(DB_PATH)
            if url.path == "/":
                html = UI.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html)
            elif url.path == "/api/state":
                self._json({
                    "model": llm.name if llm else "offline",
                    "samples": sorted(p.name for p in INVOICES.iterdir() if p.suffix in SUPPORTED),
                    "runs": db.list_runs(conn),
                    "paid_total": db.paid_total(conn),
                })
            elif url.path == "/api/source":
                run = db.get_run(conn, parse_qs(url.query).get("run", [""])[0])
                path = Path(run["source_file"]).resolve() if run else None
                if (path is None or path.parent not in (INVOICES, UPLOADS) or not path.is_file()
                        or path.suffix.lower() not in SUPPORTED):
                    self._json({"text": None})
                else:
                    doc = load(path)  # PDFs come back as the text layer the agents read
                    self._json({"text": doc.text[:20000], "pdf": path.suffix == ".pdf"})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            url = urlparse(self.path)
            try:
                conn = db.connect(DB_PATH)
                if url.path == "/api/process":
                    name = Path(json.loads(self._body())["file"]).name
                    if not (INVOICES / name).is_file():
                        raise ValueError(f"No sample file {name}")
                    with LOCK:
                        self._json(process(str(INVOICES / name), conn, llm).model_dump(mode="json"))
                elif url.path == "/api/upload":
                    name = Path(parse_qs(url.query).get("name", [""])[0]).name
                    if Path(name).suffix.lower() not in SUPPORTED or not re.fullmatch(r"[\w.\- ]{1,120}", name):
                        raise ValueError(f"Unsupported file name. Allowed types: {', '.join(sorted(SUPPORTED))}")
                    UPLOADS.mkdir(exist_ok=True)
                    stored = UPLOADS / f"{uuid.uuid4().hex[:8]}-{name}"  # never overwrite evidence of an earlier run
                    stored.write_bytes(self._body())
                    with LOCK:
                        self._json(process(str(stored), conn, llm).model_dump(mode="json"))
                elif url.path == "/api/resolve":
                    body = json.loads(self._body())
                    with LOCK:
                        r = resolve_review(body["run_id"], body["action"], body.get("note", ""), conn)
                    self._json(r.model_dump(mode="json"))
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
    llm = get_llm(model)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(llm))
    print(f"Acme AP running on http://localhost:{port}  (model: {llm.name if llm else 'offline'})")
    server.serve_forever()
