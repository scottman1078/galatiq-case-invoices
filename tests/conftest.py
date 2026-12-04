import os
import tempfile

# Keep test runs out of the real structured log (config reads this at import).
os.environ.setdefault("ACME_LOG", os.path.join(tempfile.mkdtemp(), "test.jsonl"))
