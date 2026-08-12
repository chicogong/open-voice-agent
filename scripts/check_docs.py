"""Validate repository-local links in maintained Markdown documents."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK_PATTERN = re.compile(r"(?<!!)\[[^]]+]\(([^)]+)\)")
ROOT_DOCUMENTS = ("README.md", "README.zh-CN.md", "CONTRIBUTING.md", "SECURITY.md")


def markdown_documents() -> list[Path]:
    documents = [ROOT / name for name in ROOT_DOCUMENTS]
    documents.extend(sorted((ROOT / "docs").glob("*.md")))
    documents.extend(sorted((ROOT / ".github").rglob("*.md")))
    return documents


def missing_links(document: Path) -> list[str]:
    missing: list[str] = []
    for raw_target in LINK_PATTERN.findall(document.read_text(encoding="utf-8")):
        target = raw_target.split("#", 1)[0].strip()
        if not target or "://" in target or target.startswith(("mailto:", "<")):
            continue
        resolved = (document.parent / target).resolve()
        if not resolved.is_relative_to(ROOT) or not resolved.exists():
            missing.append(f"{document.relative_to(ROOT)}: {raw_target}")
    return missing


def main() -> int:
    documents = markdown_documents()
    missing = [item for document in documents for item in missing_links(document)]
    if missing:
        print("Missing or out-of-repository Markdown links:")
        print("\n".join(f"- {item}" for item in missing))
        return 1
    print(f"Markdown links OK ({len(documents)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
