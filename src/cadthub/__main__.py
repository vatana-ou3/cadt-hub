"""Command line entry point: python -m cadthub <command>."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Khmer titles on Windows consoles
    parser = argparse.ArgumentParser(prog="cadthub", description="CADT Hub pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ingest = sub.add_parser("ingest", help="extract, dedup and chunk moodle_data -> data/processed")
    p_ingest.add_argument("-q", "--quiet", action="store_true")
    sub.add_parser("datacard", help="re-render data/DATA_CARD.md from the last ingest report")
    args = parser.parse_args(argv)

    if args.cmd == "ingest":
        from cadthub.ingest import datacard, pipeline
        pipeline.run(verbose=not args.quiet)
        datacard.write()
    elif args.cmd == "datacard":
        from cadthub.ingest import datacard
        datacard.write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
