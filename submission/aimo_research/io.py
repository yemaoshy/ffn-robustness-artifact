"""Atomic artifacts, content addressing and process locks."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def jsonl(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n" for v in values)
    path.write_text(content, encoding="utf-8")


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def code_digest():
    return digest({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted((ROOT / "aimo_research").rglob("*.py"))})


def environment():
    from importlib.metadata import version
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: version(p) for p in
                         ["torch", "transformers", "numpy", "scipy", "scikit-learn"]}}


@contextlib.contextmanager
def lock(directory):
    """One writer per stage. A killed process may require explicit stale-lock removal."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ".writer.lock"
    try:
        fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as e:
        raise RuntimeError(f"Writer lock exists: {target}; inspect PID/host before removal") from e
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"pid": os.getpid(), "host": platform.node(), "created": utcnow()}, f)
        yield
    finally:
        target.unlink(missing_ok=True)
