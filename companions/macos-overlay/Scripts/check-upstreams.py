"""Verify pinned read-only clones. Never fetch, execute upstream code, or mutate a clone."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args]).decode().strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--write", action="store_true", help="rebuild reviewed excerpts and notices")
    parser.add_argument("--app", type=Path)
    args = parser.parse_args()
    pins = json.loads((ROOT / "upstreams.json").read_text())
    swift = ["// Generated excerpts. See upstreams.json and THIRD_PARTY_NOTICES.txt.", "import Foundation"]
    notices = []
    for project in pins:
        repo = project["repo"]
        directory = args.directory / repo.split("/")[1]
        rev = project["commit"]
        url = "https://github.com/" + repo
        if git(directory, "remote", "get-url", "origin").removesuffix(".git") != url:
            raise SystemExit(f"{repo}: unexpected origin")
        if git(directory, "rev-parse", "HEAD") != rev or git(directory, "status", "--porcelain"):
            raise SystemExit(f"{repo}: pin or worktree mismatch")
        git(directory, "fsck", "--connectivity-only", "--no-progress")
        for file, digest in project["sha256"].items():
            if hashlib.sha256((directory / file).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"{repo}: unexpected content in {file}")
        notices.append(f"{url} @ {rev}\n\n" + (directory / "LICENSE").read_text().strip())
        for entry in project["excerpts"]:
            file = entry["file"]
            if file not in project["sha256"]:
                raise SystemExit(f"{repo}: missing checksum for {file}")
            swift.append(f"\n// {url}/blob/{rev}/{file}")
            swift.append("enum " + entry["enum"] + " {")
            lines = (directory / file).read_text().splitlines()
            for lo, hi in entry["lines"]:
                swift.extend(lines[lo - 1 : hi])
            swift.append("}")
        print(f"OK {repo} {rev}")
    outputs = {
        ROOT / "Guide/Upstream.swift": "\n".join(swift) + "\n",
        ROOT / "THIRD_PARTY_NOTICES.txt": "\n\n".join(notices) + "\n",
    }
    for path, expected in outputs.items():
        if args.write:
            path.write_text(expected)
        if path.read_text() != expected:
            raise SystemExit(f"Out of sync: {path}")
    if args.app:
        resource = args.app / "Contents/Resources/THIRD_PARTY_NOTICES.txt"
        if resource.read_bytes() != (ROOT / resource.name).read_bytes():
            raise SystemExit("Packaged notices differ")
        print("OK packaged notices")


if __name__ == "__main__":
    main()
