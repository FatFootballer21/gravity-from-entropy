#!/usr/bin/env python3
"""Literature monitor for GfE. Deferred: Phase 6+.

Polls the arXiv API for the phrase "gravity from entropy" and appends any new
IDs to docs/arxiv_log.md. The query below is the one used to seed this project.
"""

from __future__ import annotations

import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

QUERY = 'all:"gravity from entropy"'
URL = (
    "https://export.arxiv.org/api/query"
    f"?search_query={urllib.parse.quote(QUERY)}"
    "&sortBy=submittedDate&sortOrder=descending&max_results=50"
)

NS = {"a": "http://www.w3.org/2005/Atom"}


def fetch() -> list[tuple[str, str, str]]:
    """Fetch recent GfE papers.

    Note: on some macOS Python installs, urllib cannot find the CA bundle and
    raises CERTIFICATE_VERIFY_FAILED. Fix by pointing SSL_CERT_FILE at a real
    bundle, or install certifi. Do NOT disable verification here.
    """
    with urllib.request.urlopen(URL, timeout=30) as fh:
        root = ET.fromstring(fh.read())
    out = []
    for e in root.findall("a:entry", NS):
        out.append((
            e.find("a:id", NS).text.rsplit("/", 1)[-1],
            e.find("a:published", NS).text[:10],
            " ".join(e.find("a:title", NS).text.split()),
        ))
    return out


if __name__ == "__main__":
    for aid, date, title in fetch():
        print(f"{date}  {aid:<16} {title}")
    sys.exit(0)
