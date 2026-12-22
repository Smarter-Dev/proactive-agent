"""PDF text extraction in its own process, under memory and CPU limits.

A small PDF can expand without bound inside the parser, so it never runs in
the worker itself. Run as a script: the file on stdin, JSON on stdout.
"""

from __future__ import annotations

import io
import json
import resource
import sys

MEMORY_BYTES = 512 * 1024 * 1024
CPU_SECONDS = 20
MAX_PAGES = 300


def extract(data: bytes, stop_at: int) -> dict:
    """The text of the pages, up to the first past ``stop_at`` characters.
    ``complete`` is false when pages were left unread."""
    import pdfplumber

    pages: list[str] = []
    length = 0
    complete = True
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        total = len(pdf.pages)
        for number, page in enumerate(pdf.pages, start=1):
            pages.append(page.extract_text() or "")
            page.close()
            length += len(pages[-1]) + (2 if number > 1 else 0)
            if number < total and (length > stop_at or number >= MAX_PAGES):
                complete = False
                break
    return {"text": "\n\n".join(pages), "complete": complete}


def main() -> None:
    for limit, value in (
        (resource.RLIMIT_AS, MEMORY_BYTES),
        (resource.RLIMIT_CPU, CPU_SECONDS),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(limit, (value, value))
    result = extract(sys.stdin.buffer.read(), int(sys.argv[1]))
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    main()
