from __future__ import annotations

import argparse

from neural_fca.demo import print_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Neural FCA example")
    parser.add_argument("command", choices=["demo"])
    args = parser.parse_args(argv)
    if args.command == "demo":
        print_demo()
    return 0
