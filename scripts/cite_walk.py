#!/usr/bin/env python3
"""Find every paper that cites a GfE paper, and follow the citations onward.

The arXiv API cannot answer "who cites X". The three services that can, and what
each is actually good for (measured, not guessed):

  INSPIRE-HEP   refersto:<recid>        the only one that is clean for hep-th.
                                        32 of 33 citing works carry an arXiv id.
  OpenAlex      filter=cites:<work id>  68-69 hits, but ~55% are noise:
                                        AI-consciousness, numerology, theology.
                                        Its arXiv overlap is a strict SUBSET of
                                        INSPIRE's, so it adds nothing for our
                                        purposes but costs a lot of reading.
  Semantic Scholar                      small, rate limited, and its citation
                                        graph for this paper is incomplete.

So INSPIRE is the primary source and OpenAlex is kept only as a secondary check
(`--cross-check`). Do not "merge" the two sets: the union is dominated by
papers that merely mention the phrase "gravity from entropy".

Usage
-----
    python3 scripts/cite_walk.py                 # seeds from docs/literature.md
    python3 scripts/cite_walk.py --arxiv 2509.23987
    python3 scripts/cite_walk.py --depth 2       # follow citations of citations
    python3 scripts/cite_walk.py --cross-check   # also report OpenAlex differences

Exit code is 0 always: this is a monitor, not a gate. It writes
docs/citations.md when --write is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INSPIRE = "https://inspirehep.net/api/literature"
OPENALEX = "https://api.openalex.org/works"

# The GfE core papers. Kept here rather than parsed out of the prose in
# docs/literature.md so the tool still works if that file is reorganised.
SEEDS = [
    "2404.08556",  # A1 Quantum entropy couples matter with geometry
    "2408.14391",  # A2 Gravity from entropy  (the core paper)
    "2501.09491",  # A3 QRE of the Schwarzschild black hole
    "2503.14048",  # A4 Beyond holography
    "2510.22545",  # A5 Thermodynamics of GfE
    "2509.23987",  # B1 Inflation from entropy
    "2610.34496",  # A6 Lambda-GfE
]


def _ssl_context_note() -> None:
    """macOS python.org builds ship without a CA bundle.

    urllib then raises CERTIFICATE_VERIFY_FAILED. The fix is to point
    SSL_CERT_FILE at a real bundle (certifi works) -- NOT to disable
    verification, which would silently accept a tampered response.
    """
    if os.environ.get("SSL_CERT_FILE"):
        return
    try:
        import certifi

        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass


def _get_json(url: str) -> dict:
    req = urllib.request.Request(
        url, headers={"User-Agent": "glitch-project cite_walk/1.0"}
    )
    with urllib.request.urlopen(req, timeout=45) as fh:
        return json.load(fh)


def inspire_recid(arxiv_id: str) -> int | None:
    """Control number of the INSPIRE record for an arXiv id."""
    url = f"{INSPIRE}?q=" + urllib.parse.quote(f"arxiv:{arxiv_id}") + "&fields=control_number"
    hits = _get_json(url)["hits"]
    if not hits["hits"]:
        return None
    return hits["hits"][0]["metadata"]["control_number"]


def inspire_citing(recid: int) -> list[dict]:
    """Every INSPIRE record that cites recid, newest first."""
    out: list[dict] = []
    page = 1
    while True:
        q = urllib.parse.quote(f"refersto:recid:{recid}")
        url = f"{INSPIRE}?q={q}&size=100&page={page}&sort=mostrecent&fields=titles,arxiv_eprints,earliest_date,abstracts,authors.full_name"
        data = _get_json(url)
        hits = data["hits"]["hits"]
        if not hits:
            break
        for h in hits:
            m = h["metadata"]
            out.append(
                {
                    "arxiv": (m.get("arxiv_eprints") or [{}])[0].get("value", ""),
                    "title": " ".join(m["titles"][0]["title"].split()),
                    "date": m.get("earliest_date", ""),
                    "abstract": re.sub(
                        r"\s+", " ", (m.get("abstracts") or [{}])[0].get("value", "")
                    ),
                    "authors": [a.get("full_name", "") for a in m.get("authors", [])],
                }
            )
        if len(out) >= data["hits"]["total"]:
            break
        page += 1
    return out


def openalex_citing(doi: str) -> list[dict]:
    """Secondary source. Used only by --cross-check."""
    d = _get_json(f"{OPENALEX}/https://doi.org/{doi}")
    wid = d["id"].rsplit("/", 1)[-1]
    out: list[dict] = []
    cursor = "*"
    while cursor:
        url = (
            f"{OPENALEX}?filter=cites:{wid}&per_page=200&cursor={cursor}"
            "&select=doi,display_name,publication_date"
        )
        page = _get_json(url)
        for w in page["results"]:
            out.append(
                {
                    "doi": w.get("doi") or "",
                    "title": " ".join((w.get("display_name") or "").split()),
                    "date": w.get("publication_date") or "",
                }
            )
        cursor = page["meta"].get("next_cursor")
    return out


def known_ids() -> set[str]:
    """arXiv ids already discussed in docs/literature.md."""
    path = ROOT / "docs" / "literature.md"
    if not path.exists():
        return set()
    text = path.read_text()
    # docs/literature.md writes these as arXiv:2408.14391v7 and similar, so the
    # id must be matched with an optional version suffix and no right word
    # boundary; \b after the digits silently drops any id followed by "v".
    return set(re.findall(r"(\d{4}\.\d{4,5})(?:v\d+)?", text))


def walk(seeds: list[str], depth: int) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Breadth-first over the citation graph.

    Returns (papers, cited_by) where cited_by[id] lists the ids that cite it.
    Depth 1 is "everything citing the seeds"; depth 2 also follows each of
    those, which is how the second generation of GfE papers shows up.
    """
    papers: dict[str, dict] = {}
    cited_by: dict[str, list[str]] = {}
    frontier = list(seeds)
    seen: set[str] = set()

    for _ in range(depth):
        nxt: list[str] = []
        for ax in frontier:
            if ax in seen:
                continue
            seen.add(ax)
            recid = inspire_recid(ax)
            if recid is None:
                continue
            for p in inspire_citing(recid):
                # A seed can appear as its own citing work (INSPIRE links the
                # journal version and the preprint separately). Drop it, or the
                # graph grows a self-loop and the paper is reported as "new".
                if p["arxiv"] in seen or p["arxiv"] in seeds:
                    continue
                cid = p["arxiv"] or f"inspire:{recid}"
                cited_by.setdefault(cid, []).append(ax)
                if cid not in papers:
                    papers[cid] = p
                if p["arxiv"] and p["arxiv"] not in seen:
                    nxt.append(p["arxiv"])
        frontier = nxt
        if not frontier:
            break
    return papers, cited_by


def render(papers: dict[str, dict], cited_by: dict[str, list[str]]) -> str:
    known = known_ids()
    lines = [
        "# Citation graph for the Gravity from Entropy programme",
        "",
        "Generated by `scripts/cite_walk.py`. Do not edit by hand.",
        "",
        "Every record below has INSPIRE metadata saying it cites a GfE core paper.",
        "That is a weaker relation than `docs/literature.md`, which is curated: a",
        "citation can be a passing mention. The two lists answer different",
        "questions, so this file does not replace that one.",
        "",
        f"Total citing works found: **{len(papers)}**. "
        f"Already discussed in `docs/literature.md`: "
        f"**{sum(1 for k in papers if k in known)}**.",
        "",
    ]

    new = sorted((k for k in papers if k not in known), key=lambda k: papers[k]["date"])
    lines += [f"## Not yet in docs/literature.md ({len(new)})", ""]
    for k in new:
        p = papers[k]
        cites = ", ".join(sorted(set(cited_by.get(k, []))))
        lines += [
            f"### {k or 'no-arxiv'} — {p['title']}",
            "",
            f"- Date: {p['date']}",
            f"- Cites: {cites}",
            f"- Authors: {', '.join(p['authors'][:5]) or '—'}",
            "",
        ]
        if p["abstract"]:
            lines += [f"> {p['abstract'][:700]}", ""]

    rest = sorted((k for k in papers if k in known), key=lambda k: papers[k]["date"])
    lines += [f"## Already in docs/literature.md ({len(rest)})", ""]
    for k in rest:
        lines.append(f"- `{k}` — {papers[k]['title']} ({papers[k]['date']})")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    _ssl_context_note()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arxiv", action="append", help="seed arXiv id (repeatable)")
    ap.add_argument("--depth", type=int, default=1, help="citation hops to follow")
    ap.add_argument("--cross-check", action="store_true", help="compare with OpenAlex")
    ap.add_argument("--write", action="store_true", help="write docs/citations.md")
    args = ap.parse_args(argv)

    seeds = args.arxiv or SEEDS
    papers, cited_by = walk(seeds, args.depth)

    known = known_ids()
    new = sorted(k for k in papers if k not in known)
    print(f"seeds: {len(seeds)}   citing works: {len(papers)}   new: {len(new)}\n")
    for k in new:
        p = papers[k]
        print(f'{p["date"]}  {k:<16} {p["title"][:64]}')

    if args.cross_check:
        oa = openalex_citing("10.1103/physrevd.111.066001")
        oa_ax = {r["doi"].split("arxiv.")[-1].lower() for r in oa if "arxiv." in r["doi"]}
        ours = {k.lower() for k in papers if k and not k.startswith("inspire:")}
        print(f"\nOpenAlex hits: {len(oa)}   with an arXiv id: {len(oa_ax)}")
        print(f"  OpenAlex-only arXiv ids: {sorted(oa_ax - ours) or 'none'}")
        print(f"  INSPIRE-only (count)  : {len(ours - oa_ax)}")

    if args.write:
        out = ROOT / "docs" / "citations.md"
        out.write_text(render(papers, cited_by))
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
