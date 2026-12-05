"""Build the canonical Overleaf upload bundle from the repaired manuscript tree.

The bundle contains exactly the files needed to compile the manuscript on Overleaf:

    main.tex, references.bib, IEEEtran.cls, IEEEtran.bst,
    sections/*.tex, tables/*.tex,
    figures/FIGURE_*.pdf + FIGURE_*.png

It is built byte-for-byte from DOUBLE_COLUMN_JOURNAL_PAPER/ (no manual copies) and
refuses to write if any text member still contains a deprecated method name or a
withdrawn numerical value that is not explicitly disclosed as superseded.

Output: ODA_GAIN_FINAL_OVERLEAF_MANUSCRIPT.zip (repository root).

Usage:
    python experiments/build_overleaf_zip.py
    python experiments/build_overleaf_zip.py --check   # verify existing zip only
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(".").resolve()
TEX = ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER"
OUT = ROOT / "ODA_GAIN_FINAL_OVERLEAF_MANUSCRIPT.zip"

STALE_PATTERNS = [
    ("C-WGAN", re.compile(r"C-WGAN")),
    # withdrawn cross-scenario diagonal deltas (E1/E2)
    ("0.0296", re.compile(r"0\.0296")),
    ("0.0234", re.compile(r"0\.0234")),
    ("0.0208", re.compile(r"0\.0208")),
    ("0.0128", re.compile(r"0\.0128")),
    ("0.1381", re.compile(r"0\.1381")),
    ("0.0309", re.compile(r"0\.0309")),
    # withdrawn MDS coverage figure (X2)
    ("6.59", re.compile(r"6\.59")),
]
SUPERSEDED_MARKERS = ("superseded", "withdrawn", "deprecated", "not reproducible",
                      "no longer reported", "historical", "pre-repair", "alias")


def members() -> list[tuple[Path, str]]:
    """(canonical source path, archive member name) pairs."""
    out = [(TEX / "main.tex", "main.tex"),
           (TEX / "references.bib", "references.bib"),
           (TEX / "IEEEtran.cls", "IEEEtran.cls"),
           (TEX / "IEEEtran.bst", "IEEEtran.bst")]
    for pat, prefix in (("sections/*.tex", "sections"), ("tables/*.tex", "tables")):
        for p in sorted(TEX.glob(pat)):
            out.append((p, f"{prefix}/{p.name}"))
    for ext in ("*.pdf", "*.png"):
        for p in sorted((TEX / "figures").glob(f"FIGURE_{ext}")):
            out.append((p, f"figures/{p.name}"))
    return out


def text_member(name: str) -> bool:
    return name.endswith((".tex", ".bib", ".cls", ".bst", ".txt", ".md"))


def stale_hits(text: str) -> list[str]:
    """Stale tokens not sitting in an explicitly superseded/disclosed context."""
    hits = []
    lines = text.splitlines()
    for label, rx in STALE_PATTERNS:
        for i, line in enumerate(lines):
            if rx.search(line):
                lo, hi = max(0, i - 4), min(len(lines), i + 5)
                ctx = " ".join(lines[lo:hi]).lower()
                if not any(m in ctx for m in SUPERSEDED_MARKERS):
                    hits.append(f"{label}@line{i + 1}")
                    break
    return hits


def build() -> int:
    files = members()
    if not files:
        print("ERROR: no input files found under", TEX)
        return 1
    bad = []
    for src, name in files:
        if not src.exists():
            print(f"ERROR: missing canonical file {src}")
            return 1
        if text_member(name):
            hits = stale_hits(src.read_text(encoding="utf-8", errors="ignore"))
            if hits:
                bad.append(f"{name}: {hits}")
    if bad:
        print("REFUSING to build: stale content in canonical tree")
        for b in bad:
            print("  ", b)
        return 1

    tmp = OUT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, name in files:
            zf.write(src, arcname=name)
    tmp.replace(OUT)

    with zipfile.ZipFile(OUT) as zf:
        n = len(zf.namelist())
        size = OUT.stat().st_size
        print(f"built {OUT.name}: {n} members, {size:,} bytes")
        for name in zf.namelist():
            print("  ", name)

    # self-check: every member matches its canonical source byte-for-byte
    mismatches = []
    for src, name in files:
        with zipfile.ZipFile(OUT) as zf:
            if zf.read(name) != src.read_bytes():
                mismatches.append(name)
    if mismatches:
        print("ERROR: member mismatch after build:", mismatches)
        return 1
    print("self-check: all members byte-identical to canonical tree")
    return 0


def check() -> int:
    if not OUT.exists():
        print(f"ERROR: {OUT.name} missing")
        return 1
    bad = []
    with zipfile.ZipFile(OUT) as zf:
        names = set(zf.namelist())
        for src, name in members():
            if name not in names:
                bad.append(f"missing member {name}")
            elif text_member(name):
                hits = stale_hits(zf.read(name).decode("utf-8", errors="ignore"))
                if hits:
                    bad.append(f"{name}: {hits}")
    if bad:
        for b in bad:
            print("  ", b)
        return 1
    print(f"OK: {OUT.name} current and clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(check() if "--check" in sys.argv else build())
