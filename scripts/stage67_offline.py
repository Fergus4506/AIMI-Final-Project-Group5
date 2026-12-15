"""Run Stage 6.7 commands locally with Python network operations disabled."""
import sys
import os
import runpy
from pathlib import Path


def offline(event,args):
    if event in {"socket.connect","socket.getaddrinfo","socket.gethostbyname","socket.sendto","socket.sendmsg","socket.bind"}:
        raise PermissionError("Stage 6.7 disallows network access")


if __name__=="__main__":
    sys.addaudithook(offline)
    for key in ("POWERSHELL_TELEMETRY_OPTOUT","DOTNET_CLI_TELEMETRY_OPTOUT",
                "HF_HUB_OFFLINE","HF_HUB_DISABLE_TELEMETRY","DO_NOT_TRACK","PIP_NO_INDEX"):
        os.environ[key]="1"
    assert sys.flags.isolated and __debug__ and Path(sys.prefix).resolve()==Path(".venv").resolve()
    sys.argv=sys.argv[1:]
    assert sys.argv[0] in ("audit","oof","expert","review")
    sys.argv[0]="scripts/stage67_"+sys.argv[0]+".py"
    runpy.run_path(sys.argv[0],run_name="__main__")
