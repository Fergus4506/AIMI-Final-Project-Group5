"""Isolated entry point for repo-local Stage 7 jobs."""
import os
import runpy
import sys
from pathlib import Path


def guard(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
                 "socket.sendto", "socket.sendmsg", "socket.bind"}:
        raise PermissionError("Offline experiment")


if __name__ == "__main__":
    sys.addaudithook(guard)
    assert __debug__ and sys.flags.isolated
    assert Path(sys.prefix).resolve() == Path(".venv").resolve()
    assert Path(os.environ["TMP"]).resolve().is_relative_to(Path.cwd())
    sys.path.insert(0, str(Path("scripts").resolve()))
    sys.argv = sys.argv[1:]
    assert sys.argv[0] in ("lp","data","legacy","heads","tokens","audit","eval","review","plots","bench","cost")
    sys.argv[0] = f"scripts/stage7_{sys.argv[0]}.py"
    runpy.run_path(sys.argv[0], run_name="__main__")
