"""Shared by the host and standalone separator workers. Standard library only."""
import json
import os
import shlex
import shutil
import sys


def worker_python(exe: str, module: str) -> str | None:
    """Python interpreter for a Python entrypoint, or None if not one."""
    if os.name == "nt":
        return None
    resolved = shutil.which(exe)
    if not resolved or not os.path.isfile(resolved):
        return None
    try:
        with open(resolved, "r", encoding="utf-8", errors="replace") as f:
            head = [f.readline() for _ in range(12)]
    except OSError:
        return None
    if not head or not head[0].startswith("#!"):
        return None
    if not any(module in line for line in head[1:]):
        return None
    shebang = shlex.split(head[0][2:].strip())
    if not shebang:
        return None
    if os.path.basename(shebang[0]) == "env" and len(shebang) >= 2:
        python = shutil.which(shebang[1])
    else:
        python = shebang[0]
    if python and os.path.isfile(python) and os.access(python, os.X_OK):
        return python
    return None


def open_protocol():
    """Reserve fd 1 for JSON responses and send all library stdout to stderr."""
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)


def send(proto, payload: dict) -> None:
    proto.write(json.dumps(payload) + "\n")
    proto.flush()
