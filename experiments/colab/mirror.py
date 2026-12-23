"""Mirror a Colab run while the local computer is awake."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

root = Path("results/pipeline")
dest = root / "qwen3-8b-resume.json"
seed = root / "qwen3-8b-partial.json"


def check(previous, current):
    if (
        current["config"] != previous["config"]
        or not previous["codes"].items() <= current["codes"].items()
    ):
        raise ValueError("Incompatible checkpoint")
    for key, code in current["codes"].items():
        if not re.fullmatch("[a-f0-9]{64}", key) or not re.fullmatch(
            "[AHQN][ESCGN][012]", code
        ):
            raise ValueError("Invalid code")


def download(session, remote, local):
    return (
        subprocess.run(
            [
                str(Path.home() / ".config/colab-wsl/cli"),
                "download",
                "-s",
                session,
                "/content/" + remote,
                str(local),
            ],
            check=False,
            timeout=100,
            capture_output=True,
        ).returncode
        == 0
    )


def main(session):
    temp = dest.with_suffix(".tmp")
    previous = json.loads((dest if dest.exists() else seed).read_bytes())
    for _ in range(480):
        try:
            if download(session, "intent-progress.json", temp):
                cp = json.loads(temp.read_bytes())
                check(previous, cp)
                temp.replace(dest)
                previous = cp
                print(time.ctime(), len(cp["codes"]), flush=True)
                if download(session, "Qwen3-8B-results.zip", temp):
                    with ZipFile(temp) as z:
                        if (
                            z.testzip()
                            or json.loads(z.read("run.json")) != cp["config"]
                        ):
                            raise ValueError("Invalid archive")
                        if (
                            sum(map(len, json.loads(z.read("codes.json")).values()))
                            != 6952
                        ):
                            raise ValueError("Incomplete archive")
                    temp.replace(root / "Qwen3-8B-results.zip")
                    print("Complete", flush=True)
                    return
            else:
                print(time.ctime(), "Download failed", flush=True)
        except (
            OSError,
            ValueError,
            KeyError,
            BadZipFile,
            subprocess.TimeoutExpired,
        ) as exc:
            print(time.ctime(), type(exc).__name__, flush=True)
        time.sleep(90)


if __name__ == "__main__":
    main(sys.argv[1])
