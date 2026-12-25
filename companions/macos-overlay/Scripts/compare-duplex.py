"""Compare installed Build 5/6 workers with synthetic 48 kHz mono PCM16 fixtures only."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path.home() / "Library/Application Support/XiaoO"


def replay(version, mic, reference=None):
    runtime = "duplex-040b2" if version == 5 else "duplex-b6"
    cmd = [
        str(root / runtime / "bin/python"),
        "-I",
        "-m",
        "open_voice_agent.desktop_audio",
        str(root / "models"),
        "48000",
    ]
    data = mic
    if version == 6 and reference is not None:
        cmd.append("--paired")
        data = np.column_stack((mic, reference))
    proc = subprocess.run(cmd, input=data.tobytes(), stdout=subprocess.PIPE, check=True, timeout=60)
    return [
        (e["type"], e["at"], e.get("text"))
        for e in map(json.loads, proc.stdout.splitlines())
        if e["type"] in ("onset", "final")
    ]


def main():
    speech = np.fromfile(sys.argv[1], dtype="<i2")
    near = np.fromfile(sys.argv[2], dtype="<i2")
    echo = np.zeros_like(speech)
    echo[4320:] = speech[:-4320] // 3
    mixed = echo.copy()
    window = mixed[48000 : 48000 + len(near)]
    window[:] = (window.astype(float) + near).clip(-32768, 32767)
    for name, mic, ref in [("clean", speech, None), ("echo", echo, speech), ("mixed", mixed, speech)]:
        for version in (5, 6):
            print(name, version, replay(version, mic, ref), flush=True)


if __name__ == "__main__":
    main()
