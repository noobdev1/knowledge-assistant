"""Command line: bulk-ingest a folder of PDFs, ask a question, or reindex.

    python -m app.cli ingest ./samples
    python -m app.cli ask "How many days of annual leave do I get?"
    python -m app.cli reindex          # after switching between stub and Gemini
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import answer_question
from .ingest import IngestError, ingest_pdf, reindex_all
from .services import build_services


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="knowledge-assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest"); p.add_argument("folder", type=Path)
    p = sub.add_parser("ask"); p.add_argument("question")
    sub.add_parser("reindex")
    args = parser.parse_args(argv)
    svc = build_services()
    print(f"[mode={svc.settings.resolved_mode} embedder={svc.embedder.name}]")

    if args.cmd == "ingest":
        pdfs = sorted(args.folder.rglob("*.pdf"))
        for i, pdf in enumerate(pdfs, 1):
            try:
                r = ingest_pdf(svc, pdf.name, pdf.read_bytes())
                print(f"[{i}/{len(pdfs)}] {r.status:16} {r.filename} ({r.pages} pages, {r.chunks} chunks)")
            except IngestError as exc:
                print(f"[{i}/{len(pdfs)}] FAILED           {pdf.name}: {exc}")
    elif args.cmd == "reindex":
        for r in reindex_all(svc):
            print(f"reindexed {r.filename} ({r.chunks} chunks)")
    else:
        a = answer_question(svc, args.question)
        print(a.answer)
        for c in a.citations:
            where = f"{c.title}, page {c.page}" if c.kind == "document" else f"{c.title} ({c.url})"
            print(f"  [{c.tag}] {where}")
        for w in a.warnings:
            print(f"  ! {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
