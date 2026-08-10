"""Command-line entry point."""

from __future__ import annotations

import argparse

from open_voice_agent import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ova", description="Open Voice Agent development tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("info", help="show the local runtime status")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "info":
        print(f"Open Voice Agent {__version__} — v0.1 Correct Turns")

