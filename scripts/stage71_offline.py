"""Isolated entry point for repo-local Stage 7.1 jobs."""
import os
import runpy
import sys
from pathlib import Path


def guard(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        name=os.fsdecode(args[0]).lower().replace("\\","/")
        if name.endswith("/validation.csv") or "/idrid/" in name or name.endswith("/test.csv"):
            raise PermissionError("Out-of-scope input")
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
    assert sys.argv[0] in ("capacity","ops","cost","verify","decisions","gpu","summary","qa")
    sys.argv[0] = f"scripts/stage71_{sys.argv[0]}.py"
    # Keep ownership even if the parent queue disappears during a GPU job.
    if sys.argv[0] == "scripts/stage71_gpu.py":
        import msvcrt
        with open("artifacts/aptos_lp/stage7_1/run01/gpu.lock", "a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        runpy.run_path(sys.argv[0], run_name="__main__")
