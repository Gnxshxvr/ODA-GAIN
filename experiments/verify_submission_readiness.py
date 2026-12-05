"""Automated submission-readiness verification for the ODA-GAIN package.

Independently re-derives every headline number from the frozen artifacts and checks the
structural claims made in README.md / SOURCE_OF_TRUTH.md. Read-only except for a temporary
statistics rebuild under audit_output/.

Usage:
    python experiments/verify_submission_readiness.py            # human-readable
    python experiments/verify_submission_readiness.py --quiet    # summary only

Exit code 0 iff no CRITICAL or HIGH check failed.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import os
import re
import statistics as st
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(".").resolve()
RESULTS: list[dict] = []
CANON_PDF = ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER" / "ODA_GAIN_FINAL_SUBMISSION.pdf"
CANON_PDF_SHA = "7d8189e426c33d994da5c2e1afc25ee7dd4de2a9c268b2e1a6f2f8426aa0c931"
TIER1 = ["CA-LP1", "US-Me6", "US-UMB"]
SCEN = ["S1", "S2", "S3", "S4"]
SEEDS = [1, 2, 3, 4, 5]
LEARNED = {"GRU-D": "GRU_D", "BRITS": "BRITS", "CWGAIN-GP": "CWGAIN_GP",
           "GRUI-GAN": "GRUI_GAN", "SAITS": "SAITS", "CSDI": "CSDI"}
CLASSICAL = {"locf": "LOCF", "climatology": "Climatology", "median": "Median",
             "linear": "Linear", "spline": "Spline", "mice": "MICE", "knn_5": "kNN-5"}


def add(check_id, category, desc, ok, detail=""):
    RESULTS.append({"id": check_id, "category": category, "desc": desc,
                    "status": "PASS" if ok else "FAIL", "detail": detail})
    return ok


def warn(check_id, category, desc, detail=""):
    RESULTS.append({"id": check_id, "category": category, "desc": desc,
                    "status": "WARN", "detail": detail})


def rel(p) -> str:
    """Path relative to the repo root, robust to relative glob results."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def non_archive_files(patterns, suffixes):
    out = []
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            pp = Path(p)
            if any(part in {"archive", "artifacts", ".git", "__pycache__"} for part in pp.parts):
                continue
            if pp.suffix in suffixes:
                out.append(pp)
    return out


def super_seded_context(path: Path, needle: str, window: int = 4) -> bool:
    """True if every occurrence of `needle` is within `window` lines of a
    superseded/withdrawn/deprecated marker (i.e. it is explicitly disclosed)."""
    markers = ("superseded", "withdrawn", "deprecated", "not reproducible",
               "no longer reported", "historical", "pre-repair", "alias")
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return True
    ok = True
    for i, line in enumerate(lines):
        if needle in line:
            lo, hi = max(0, i - window), min(len(lines), i + window + 1)
            ctx = " ".join(lines[lo:hi]).lower()
            if not any(m in ctx for m in markers):
                ok = False
    return ok


def check_stale_zip(zp, window: int = 4) -> list[str]:
    """Scan text members of an Overleaf zip for undisclosed stale tokens."""
    if zp is None:
        return ["no overleaf zip"]
    pats = ["C-WGAN", "0.0296", "0.0234", "0.0208", "0.0128", "0.1381", "0.0309", "6.59"]
    markers = ("superseded", "withdrawn", "deprecated", "not reproducible",
               "no longer reported", "historical", "pre-repair", "alias")
    out = []
    with zipfile.ZipFile(zp) as zf:
        for name in zf.namelist():
            if not name.endswith((".tex", ".bib", ".txt", ".md")):
                continue
            lines = zf.read(name).decode("utf-8", "ignore").splitlines()
            for needle in pats:
                for i, line in enumerate(lines):
                    if needle in line:
                        lo, hi = max(0, i - window), min(len(lines), i + window + 1)
                        ctx = " ".join(lines[lo:hi]).lower()
                        if not any(m in ctx for m in markers):
                            out.append(f"{name}:{needle}")
                        break
    return out


# ---------------------------------------------------------------------------
# 1. Structural checks
# ---------------------------------------------------------------------------
def check_structure():
    tex = ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER"
    add("S1", "CRITICAL", "exactly one canonical manuscript LaTeX tree",
        all((tex / f).exists() for f in ("main.tex", "references.bib")) and
        all(p.exists() for p in tex.glob("sections/0*.tex")) and
        all(p.exists() for p in tex.glob("tables/*.tex")),
        "DOUBLE_COLUMN_JOURNAL_PAPER/")

    root_pdfs = [p for p in ROOT.glob("*.pdf")]
    add("S2", "CRITICAL", "exactly one PDF in the submission root", len(root_pdfs) == 1,
        ", ".join(p.name for p in root_pdfs))

    copies = [CANON_PDF, ROOT / "ODA_GAIN_DOUBLE_COLUMN_FINAL_SUBMISSION.pdf",
              tex / "main.pdf"]
    hashes = {sha256(p) for p in copies if p.exists()}
    add("S3", "CRITICAL", "canonical PDF copies are byte-identical", len(hashes) == 1,
        f"{len(hashes)} distinct hash(es)")

    actual = sha256(CANON_PDF) if CANON_PDF.exists() else "MISSING"
    add("S4", "CRITICAL", "final PDF SHA-256 matches the recorded value",
        actual == CANON_PDF_SHA, f"actual={actual[:32]}…")

    readme = (ROOT / "README.md").read_text(encoding="utf-8", errors="ignore")
    add("S5", "HIGH", "README records the canonical PDF hash",
        CANON_PDF_SHA[:32] in readme, "")

    # method-name mixture across non-archive sources
    pats = ["DOUBLE_COLUMN_JOURNAL_PAPER/**/*", "experiments/*.py", "src/**/*.py",
            "publication_build/*.py", "TABLE_RESULTS/**/*", "*.md", "*.py"]
    mixed = []
    allow = {"DEPRECATED_NAMES.md", "verify_submission_readiness.py"}
    for p in non_archive_files(pats, {".tex", ".py", ".md", ".csv", ".bbl", ".fig"}):
        if p.name in allow:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "C-WGAN" in txt and not super_seded_context(p, "C-WGAN"):
            mixed.append(rel(p))
    add("S6", "CRITICAL", "no C-WGAN-GP / CWGAIN-GP naming mixture in sources",
        not mixed, "; ".join(mixed[:5]))

    fig_bad, fig_ok = [], 0
    for p in list((ROOT / "TABLE_RESULTS/figures").glob("FIGURE_*.pdf")) + \
             list((tex / "figures").glob("FIGURE_*.pdf")):
        text = "\n".join(page.get_text() for page in pymupdf.open(p))
        if "C-WGAN" in text:
            fig_bad.append(rel(p))
        if "CWGAIN" in text:
            fig_ok += 1
    add("S7", "CRITICAL", "all figures use the canonical method name", not fig_bad,
        f"{fig_ok} figures contain CWGAIN-GP; bad={fig_bad}")

    pdf_text = "\n".join(page.get_text() for page in pymupdf.open(CANON_PDF))
    add("S8", "CRITICAL", "canonical PDF uses only CWGAIN-GP",
        "C-WGAN" not in pdf_text and "CWGAIN" in pdf_text,
        f"CWGAIN={pdf_text.count('CWGAIN')} C-WGAN={pdf_text.count('C-WGAN')}")

    # canonical Overleaf bundle: exactly one, byte-identical to the tree
    zips = sorted(ROOT.glob("*OVERLEAF_MANUSCRIPT*.zip"))
    zp = zips[0] if len(zips) == 1 else None
    n_memb, mism = 0, []
    if zp is not None:
        with zipfile.ZipFile(zp) as zf:
            for m in zf.namelist():
                if m.endswith((".tex", ".bib", ".cls", ".bst", ".png", ".pdf")):
                    src = tex / m
                    n_memb += 1
                    if not src.exists() or zf.read(m) != src.read_bytes():
                        mism.append(m)
    add("S9", "CRITICAL", "exactly one Overleaf bundle, byte-identical to canonical tree",
        zp is not None and n_memb > 0 and not mism,
        f"{zp.name if zp else zips} members_checked={n_memb} mismatched={mism}")
    zip_stale = check_stale_zip(zp)
    add("S10", "HIGH", "Overleaf bundle carries no undisclosed stale names/values",
        zp is not None and not zip_stale, "; ".join(zip_stale[:6]))


# ---------------------------------------------------------------------------
# 2. Numerical reconciliation
# ---------------------------------------------------------------------------
def load_method_scenario_values():
    """method -> scenario -> {(site, seed): macro_average.nrmse} from frozen artifacts."""
    vals = defaultdict(lambda: defaultdict(dict))
    for path in glob.glob("results/experiments/*.json"):
        m = re.search(r"(CA-LP1|US-Me6|US-UMB)_(S\d)_(A1|A4)_seed(\d+)\.json$",
                      path.replace("\\", "/"))
        if not m:
            continue
        d = json.load(open(path, encoding="utf-8"))
        name = f"ODA-GAIN ({m.group(3)})"
        vals[name][m.group(2)][(m.group(1), int(m.group(4)))] = \
            d["test_metrics"]["overall"]["macro_average"]["nrmse"]
    for path in glob.glob("results/baselines/learned_*.json"):
        m = re.search(r"learned_(\w+?)_(CA-LP1|US-Me6|US-UMB)_(S\d)_seed(\d+)\.json$",
                      path.replace("\\", "/"))
        if not m:
            continue
        d = json.load(open(path, encoding="utf-8"))
        name = {v: k for k, v in LEARNED.items()}[m.group(1)]
        vals[name][m.group(3)][(m.group(2), int(m.group(4)))] = \
            d["test_metrics"]["overall"]["macro_average"]["nrmse"]
    for path in glob.glob("results/baselines/classical_*.json"):
        m = re.search(r"classical_(CA-LP1|US-Me6|US-UMB)_(S\d)_seed(\d+)\.json$",
                      path.replace("\\", "/"))
        if not m:
            continue
        d = json.load(open(path, encoding="utf-8"))
        for key, disp in CLASSICAL.items():
            vals[disp][m.group(2)][(m.group(1), int(m.group(3)))] = \
                d["baselines"][key]["macro_average"]["nrmse"]
    with open("results/mds_results.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["site"] in TIER1:
                vals["MDS"][r["scenario"]][(r["site"], int(r["seed"]))] = float(r["macro_nrmse"])
    return vals


def check_tables():
    base = pd.read_csv("publication_build/tables/table1_baselines_50ep.csv").set_index("method")
    vals = load_method_scenario_values()
    name_map = {"locf": "LOCF", "GRU-D": "GRU-D", "GRUI-GAN": "GRUI-GAN",
                "CWGAIN-GP": "CWGAIN-GP", "ODA-GAIN (A4)": "ODA-GAIN (A4)",
                "ODA-GAIN (A1)": "ODA-GAIN (A1)", "climatology": "Climatology",
                "linear": "Linear", "spline": "Spline", "BRITS": "BRITS", "MDS": "MDS",
                "mice": "MICE", "knn_5": "kNN-5", "SAITS": "SAITS", "CSDI": "CSDI",
                "median": "Median"}

    mean_ok = sd_ok = 0
    mean_tot = sd_tot = 0
    for m, key in name_map.items():
        for sc in SCEN:
            if sc not in vals[key]:
                continue
            arr = np.array(list(vals[key][sc].values()), dtype=float)
            mean_tot += 1
            if abs(round(float(arr.mean()), 4) - float(base.loc[m, f"{sc}_NRMSE_mean"])) < 1e-9:
                mean_ok += 1
            if len(arr) > 1:
                sd_tot += 1
                if abs(round(float(arr.std(ddof=1)), 4) - float(base.loc[m, f"{sc}_NRMSE_sd"])) < 1e-9:
                    sd_ok += 1
    add("N1", "CRITICAL", "Table III means reproduce from artifacts",
        mean_ok == mean_tot and mean_tot == 64, f"{mean_ok}/{mean_tot}")
    add("N2", "CRITICAL", "Table III SDs reproduce from artifacts",
        sd_ok == sd_tot and sd_tot == 64, f"{sd_ok}/{sd_tot}")

    # Table III (manuscript) vs generated CSV: row-wise cell comparison
    tex = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab03_primary_benchmark.tex").read_text(encoding="utf-8")
    display = ["LOCF", "GRU-D", "GRUI-GAN", "CWGAIN-GP", "ODA-GAIN (A4)", "ODA-GAIN (A1)",
               "Climatology", "Linear", "Spline", "BRITS", "MDS", "MICE", "kNN-5",
               "SAITS", "CSDI", "Median"]
    csv_key = {"CWGAIN-GP": "CWGAIN-GP", "kNN-5": "knn_5", "Linear": "linear",
               "Spline": "spline", "MDS": "MDS", "MICE": "mice", "Median": "median",
               "Climatology": "climatology", "LOCF": "locf"}
    t3_ok = t3_tot = 0
    for line in tex.splitlines():
        nums = re.findall(r"([\d.]+)\}? \$\\pm\$ ([\d.]+)", line)
        if len(nums) != 4:
            continue
        found = None
        for disp in sorted(display, key=len, reverse=True):
            if disp in line:
                found = disp
                break
        if not found:
            continue
        key = csv_key.get(found, found)
        for sc, (mean_s, sd_s) in zip(SCEN, nums):
            t3_tot += 2
            t3_ok += int(abs(float(mean_s) - float(base.loc[key, f"{sc}_NRMSE_mean"])) < 5e-5)
            t3_ok += int(abs(float(sd_s) - float(base.loc[key, f"{sc}_NRMSE_sd"])) < 5e-5)
    add("N3", "CRITICAL", "manuscript Table III cells match generated values",
        t3_ok == t3_tot and t3_tot == 128, f"{t3_ok}/{t3_tot} cells")

    # Table V paired contrasts (mean/median/sd/cells-better) from artifacts
    def paired(method):
        out = {}
        for sc in SCEN:
            a4 = vals["ODA-GAIN (A4)"][sc]
            other = vals[method][sc]
            keys = sorted(set(a4) & set(other))
            d = np.array([a4[k] - other[k] for k in keys], dtype=float)  # table sign: + = A4 worse
            out[sc] = (len(keys), float(d.mean()), float(np.median(d)),
                       float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                       int((d < 0).sum()))
        return out

    tab04 = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab04_paired_contrasts.tex").read_text(encoding="utf-8")
    got4 = re.findall(r"([+-][\d.]+) & ([+-][\d.]+) & ([\d.]+) & \$p = ([\d.]+)\$", tab04)
    ncell = re.findall(r"& (\d+) / 15 &", tab04)
    want4, matched, matched_better = [], 0, 0
    for label in ["BRITS", "GRU-D", "GRUI-GAN", "CWGAIN-GP"]:
        stats = paired(label)
        for sc in SCEN:
            _n, mean, med, sd, better = stats[sc]
            want4.append((mean, med, sd))
    for (g_mean, g_med, g_sd, _p), (w_mean, w_med, w_sd) in zip(got4, want4):
        if all(abs(float(g) - w) < 5e-5 for g, w in ((g_mean, w_mean), (g_med, w_med), (g_sd, w_sd))):
            matched += 1
    better_want = [str(paired(l)[sc][4]) for l in ["BRITS", "GRU-D", "GRUI-GAN", "CWGAIN-GP"] for sc in SCEN]
    matched_better = sum(1 for a, b in zip(ncell, better_want) if a == b)
    add("N4", "CRITICAL", "Table V paired contrast values reproduce from artifacts",
        matched == 16 and len(got4) == 16 and matched_better == 16,
        f"{matched}/16 numeric triples, {matched_better}/16 cell counts")

    # Table IV duration strata
    tex6 = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab06_duration_stratified.tex").read_text(encoding="utf-8")
    vals_dur = defaultdict(dict)
    for path in glob.glob("results/experiments/*.json"):
        m = re.search(r"(CA-LP1|US-Me6|US-UMB)_(S\d)_(A1|A4)_seed(\d+)\.json$",
                      path.replace("\\", "/"))
        if not m:
            continue
        d = json.load(open(path, encoding="utf-8"))
        by = (d["test_metrics"].get("stratified") or {}).get("by_duration") or {}
        for thr, v in by.items():
            macro = (v or {}).get("macro_average") or {}
            if macro.get("nrmse") is not None and macro["nrmse"] == macro["nrmse"]:
                vals_dur[(m.group(2), m.group(3), thr)][(m.group(1), int(m.group(4)))] = \
                    float(macro["nrmse"])
    dur_ok = dur_tot = 0
    for row in re.findall(r"\\textbf\{(S\d)\} & \\textbf\{(A[14])\} & ([\d.]+|---) & ([\d.]+|---) & ([\d.]+|---) & ([\d.]+|---) & ([\d.]+|---)", tex6):
        sc, arm = row[0], row[1]
        for thr, shown in zip([">=6h", ">=12h", ">=24h", ">=72h", ">=168h"], row[2:]):
            arr = list(vals_dur.get((sc, arm, thr), {}).values())
            if not arr:
                dur_tot += 1
                dur_ok += int(shown == "---")
                continue
            dur_tot += 1
            dur_ok += int(abs(round(float(np.mean(arr)), 4) - float(shown)) < 5e-5)
    add("N5", "CRITICAL", "duration-stratified table cells reproduce (incl. E13 rounding)",
        dur_ok == dur_tot and dur_tot == 30, f"{dur_ok}/{dur_tot}")

    # Table VI statistics: CI/p internal consistency
    stat = pd.read_csv("FINAL_STATISTICAL_RESULTS_50E.csv")
    bad = []
    for _, r in stat.iterrows():
        ci_excl = (r["ci_95_normR_low"] > 0) or (r["ci_95_normR_high"] < 0)
        sig = r["bootstrap_p"] < 0.05
        if ci_excl != bool(sig):
            bad.append(f"{r['scenario']}/{r['baseline']}")
    add("N6", "CRITICAL", "Table VI CI/p internal consistency (28/28 rows)", not bad,
        f"inconsistent rows: {bad}")

    # Table IX per-site
    per_site = {}
    ns = {}
    for path in glob.glob("results/experiments/*.json"):
        m = re.search(r"(CA-LP1|US-Me6|US-UMB|US-ARM|US-GLE|US-ICs|US-NR1)_(S\d)_A4_seed(\d+)\.json$",
                      path.replace("\\", "/"))
        if not m:
            continue
        d = json.load(open(path, encoding="utf-8"))
        per_site.setdefault((m.group(1), m.group(2)), []).append(
            d["test_metrics"]["overall"]["macro_average"]["nrmse"])
        ns.setdefault(m.group(1), set()).add(len(d["test_metrics"]["window_errors"]))
    tex8 = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab08_per_site.tex").read_text(encoding="utf-8")
    site_ok = site_tot = n_ok = 0
    want_n = {"CA-LP1": "122", "US-Me6": "90", "US-UMB": "40", "US-ARM": "4",
              "US-GLE": "102", "US-ICs": "5", "US-NR1": "51"}
    for line in tex8.splitlines():
        m = re.match(r"\\texttt\{([\w-]+)\} & .* & (Tier-[123] \w+) & (\d+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+)", line)
        if not m:
            continue
        site = m.group(1)
        n_ok += int(m.group(3) == want_n[site] and ns[site] == {int(want_n[site])})
        for sc, shown in zip(SCEN, m.groups()[3:]):
            arr = per_site[(site, sc)]
            site_tot += 1
            site_ok += int(abs(round(float(np.mean(arr)), 4) - float(shown)) < 5e-5)
    add("N8", "CRITICAL", "per-site table values reproduce from artifacts",
        site_ok == site_tot == 28, f"{site_ok}/{site_tot}")
    add("N9", "HIGH", "per-site table reports held-out window counts n",
        n_ok == 7, f"{n_ok}/7 n values verified")

    # Table X cross-scenario
    summ = json.load(open("results/cross_scenario/cross_scenario_summary.json", encoding="utf-8"))
    tex10 = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab09_cross_scenario.tex").read_text(encoding="utf-8")
    matrix_vals = [f"{summ['matrix'][f'{tr}->{te}']:.4f}" for tr in SCEN for te in SCEN]
    got_matrix = [m for m in re.findall(r"(?:\\textbf\{)?(0\.\d{4})\}? \$\\pm\$", tex10)]
    add("N10", "CRITICAL", "cross-scenario matrix (16/16) matches summary artifact",
        len(got_matrix) == 16 and all(a == b for a, b in zip(got_matrix, matrix_vals)),
        f"{len(got_matrix)} values compared")
    deltas = [f"{summ['row_stats'][tr]['mean_delta']:+.4f}" for tr in SCEN]
    got_deltas = re.findall(r"\$([+-]0\.\d{4})\$ & \d+/45", tex10)
    add("N11", "CRITICAL", "cross-scenario row deltas match recomputed statistics",
        got_deltas == deltas, f"tex={got_deltas} expected={deltas}")
    pair = summ["pair_stats"]
    add("N12", "HIGH", "S2/S3/S4 -> S1 beats matched training in 15/15 cells each",
        all(pair[f"{tr}->S1"]["cells_better_than_matched"] == 15 for tr in ["S2", "S3", "S4"]),
        "")
    add("N13", "HIGH", "no claim that the diagonal is optimal in every row",
        "optimal in every row" not in
        (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/sections/06_results.tex").read_text(encoding="utf-8"),
        "")

    # Table XI LOSO
    loso = defaultdict(list)
    for path in glob.glob("results/loso/*.json"):
        d = json.load(open(path, encoding="utf-8"))
        mm = d["test_results"]["overall"]["macro_average"]
        loso[d["held_out_site"]].append(mm)
    tex11 = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab10_loso.tex").read_text(encoding="utf-8")
    loso_ok = loso_tot = 0
    for line in tex11.splitlines():
        m = re.match(r"\\texttt\{([\w-]+)\} & .* & ([\d.]+) \$\\pm\$ ([\d.]+) & ([\d.]+) & ([\d.]+) & (-?[\d,]+\.\d+) & ", line)
        if not m:
            continue
        site = m.group(1)
        rows = loso[site]
        want = [f"{np.mean([r['nrmse'] for r in rows]):.4f}", f"{np.std([r['nrmse'] for r in rows], ddof=1):.4f}",
                f"{np.mean([r['rmse'] for r in rows]):.4f}", f"{np.mean([r['mae'] for r in rows]):.4f}",
                f"{np.mean([r['r2'] for r in rows]):.4f}"]
        got = [m.group(2), m.group(3), m.group(4), m.group(5), m.group(6).replace(",", "")]
        for g, w in zip(got, want):
            loso_tot += 1
            loso_ok += int(abs(float(g) - float(w)) < 5e-5)
    add("N14", "CRITICAL", "LOSO table values reproduce from artifacts",
        loso_ok == loso_tot and loso_tot >= 35, f"{loso_ok}/{loso_tot}")

    # Table VII ablation: 8 arms x (50ep,15ep) x 4 scenarios, Tier-1 pooled (n=15)
    def arm_mean(dirname, arm, sc):
        out = []
        for site in TIER1:
            for k in range(1, 6):
                p = Path(dirname) / f"{site}_{sc}_{arm}_seed{k}.json"
                if p.exists():
                    out.append(json.load(open(p, encoding="utf-8"))["test_metrics"]
                               ["overall"]["macro_average"]["nrmse"])
        return out

    tex5 = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab05_ablation.tex").read_text(encoding="utf-8")
    ab_ok = ab_tot = 0
    for line in tex5.splitlines():
        if "textbf" not in line or " & " not in line or not line.rstrip().endswith("\\\\"):
            continue
        parts = [p.strip().rstrip("\\").strip() for p in line.split(" & ")]
        nums = parts[-8:]
        if len(nums) != 8 or not all(re.fullmatch(r"0\.\d{4}", n) for n in nums):
            continue
        label = parts[0].replace(r"\boldsymbol{\tau}", "tau").replace("$", "")
        label = re.sub(r"[{}$]", "", re.sub(r"\\[a-zA-Z]+", "", label))
        for sc, s50, s15 in zip(SCEN, nums[:4], nums[4:]):
            a50 = arm_mean("results/experiments", label, sc)
            a15 = arm_mean("results/final_verified_v2/experiments", label, sc)
            ab_tot += 2
            ab_ok += int(len(a50) == 15 and abs(round(float(np.mean(a50)), 4) - float(s50)) < 5e-5)
            ab_ok += int(len(a15) == 15 and abs(round(float(np.mean(a15)), 4) - float(s15)) < 5e-5)
    add("N15", "CRITICAL", "ablation table (Table VII) 8 arms x 8 columns reproduce",
        ab_ok == ab_tot and ab_tot == 64, f"{ab_ok}/{ab_tot}")

    # Table VIII per-variable NRMSE for A4 (mean over Tier-1, n=15)
    tex7 = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab07_per_variable.tex").read_text(encoding="utf-8")
    vars7 = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]
    pv_ok = pv_tot = 0
    for line in tex7.splitlines():
        m7 = re.match(r"\\textbf\{(S\d)\} & (.+) \\\\\s*$", line.strip())
        if not m7:
            continue
        for var, shown in zip(vars7, re.findall(r"0\.\d{4}", m7.group(2))):
            arr = [json.load(open(f"results/experiments/{site}_{m7.group(1)}_A4_seed{k}.json",
                                  encoding="utf-8"))["test_metrics"]["overall"][var]["nrmse"]
                   for site in TIER1 for k in range(1, 6)]
            pv_tot += 1
            pv_ok += int(abs(round(float(np.mean(arr)), 4) - float(shown)) < 5e-5)
    add("N16", "CRITICAL", "per-variable table (Table VIII) 7 variables x 4 scenarios reproduce",
        pv_ok == pv_tot and pv_tot == 28, f"{pv_ok}/{pv_tot}")


def check_pdf_and_build():
    log = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/main.log")
    if not log.exists():
        return add("P1", "CRITICAL", "LaTeX build log present", False, "main.log missing")
    txt = log.read_text(encoding="utf-8", errors="ignore")
    add("P1", "CRITICAL", "clean LaTeX build (0 errors)", txt.count("\n! ") == 0,
        f"{txt.count(chr(10) + '! ')} errors")
    add("P2", "CRITICAL", "no undefined references or citations", "undefined" not in txt, "")
    overfull = [float(m) for m in re.findall(r"Overfull \\hbox \((\d+\.\d+)pt", txt)]
    big = [x for x in overfull if x > 20.0]
    add("P3", "MEDIUM", "no significant overfull hboxes (>20pt)",
        not big, f"max={max(overfull) if overfull else 0}pt, n>20pt={len(big)}")

    doc = pymupdf.open(CANON_PDF)
    blank = [i + 1 for i, page in enumerate(doc) if len(page.get_text().strip()) < 40]
    add("P4", "CRITICAL", "no blank pages in the final PDF", not blank,
        f"blank={blank}, pages={doc.page_count}")
    add("P5", "HIGH", "PDF page count recorded is accurate (19 pages)",
        doc.page_count == 19, f"{doc.page_count} pages")

    # every table file is input somewhere and every figure referenced
    inputs = set()
    for p in list((ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/sections").glob("*.tex")) + \
             [ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/main.tex"]:
        inputs |= set(re.findall(r"\\input\{(tables/[^}]+)\}", p.read_text(encoding="utf-8")))
    table_files = {f"tables/{p.name}" for p in (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/tables").glob("*.tex")}
    add("P6", "HIGH", "all table files are included by the manuscript",
        table_files <= inputs, f"missing={sorted(table_files - inputs)}")
    figs = set(re.findall(r"\\includegraphics\[[^\]]*\]\{figures/([^}]+)\}",
                          "".join(p.read_text(encoding="utf-8") for p in
                                  (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/sections").glob("*.tex"))))
    fig_ok = all((ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/figures" / f).exists() for f in figs)
    add("P7", "HIGH", "all referenced figures exist and render",
        fig_ok and len(figs) == 6, f"{sorted(figs)}")


def check_masks_and_ckpts():
    out = subprocess.run([sys.executable, "experiments/rebuild_mask_vault.py", "--verify"],
                         capture_output=True, text=True)
    line = [l for l in out.stdout.splitlines() if "OK" in l or "MATCH" in l or "SUMMARY" in l]
    add("M1", "CRITICAL", "140/140 mask hashes verified against run artifacts",
        out.returncode == 0 and re.search(r"MISMATCHED\s*:\s*0", out.stdout) is not None
        and re.search(r"(?<!MIS)MATCHED|OK\s*:\s*140", out.stdout) is not None,
        " | ".join(line[-2:]))
    # no-overwrite negative control
    sys.path.insert(0, str(ROOT))
    from src.masking.vault import MaskVault, MaskVaultIntegrityError  # noqa: E402
    try:
        v = MaskVault()
        v.get_test_masks("CA-LP1", "S1", seed=1, n_windows=9)
        add("M2", "CRITICAL", "MaskVault refuses silently regenerating a mismatched mask",
            False, "no exception raised")
    except MaskVaultIntegrityError:
        add("M2", "CRITICAL", "MaskVault refuses silently regenerating a mismatched mask",
            True, "MaskVaultIntegrityError raised")
    except Exception as e:  # pragma: no cover
        add("M2", "CRITICAL", "MaskVault refuses silently regenerating a mismatched mask",
            False, f"unexpected {type(e).__name__}: {e}")

    missing = []
    n_ref = 0
    patterns = [("results/experiments/*.json", None), ("results/baselines/learned_*.json", None)]
    for pat, _ in patterns:
        for path in glob.glob(pat):
            d = json.load(open(path, encoding="utf-8"))
            cp = d.get("checkpoint_path")
            if cp:
                n_ref += 1
                if not (ROOT / cp.replace("\\", "/")).exists():
                    missing.append(cp)
    add("M3", "CRITICAL", "1,000/1,000 referenced primary checkpoints present",
        n_ref == 1000 and not missing, f"referenced={n_ref}, missing={len(missing)}")


def check_stats_regen():
    tmp = ROOT / "audit_output" / "tmp_stats_rebuild.csv"
    env = dict(os.environ, REBUILD_OUT=str(tmp))
    out = subprocess.run([sys.executable, "experiments/rebuild_final_statistics.py"],
                         capture_output=True, text=True, env=env)
    ok = out.returncode == 0 and tmp.exists() and sha256(tmp) == sha256(ROOT / "FINAL_STATISTICAL_RESULTS_50E.csv")
    add("N7b", "CRITICAL", "statistics CSV regenerates byte-identically", ok,
        "" if ok else out.stdout[-200:] + out.stderr[-200:])
    if tmp.exists():
        tmp.unlink()


def check_tests():
    out = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"],
                         capture_output=True, text=True)
    tail = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    add("T1", "CRITICAL", "test suite passes", out.returncode == 0 and "63 passed" in out.stdout,
        tail)


def check_references():
    bib = (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cites = set()
    for p in (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/sections").glob("*.tex"):
        cites |= set(re.findall(r"\\cite\{([^}]+)\}", p.read_text(encoding="utf-8")))
    cites = {k.strip() for group in cites for k in group.split(",")}
    nocite = set(re.findall(r"\\nocite\{([^}]+)\}",
                            (ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER/main.tex").read_text(encoding="utf-8")))
    uncited = keys - cites - nocite
    add("R1", "HIGH", "all bibliography entries are cited",
        not uncited and len(keys) == 28, f"entries={len(keys)}, uncited={sorted(uncited)}")
    dois = {
        "wang2024cwgain": "10.1016/j.knosys.2023.111215",
        "irvin2021gapfilling": "10.1016/j.agrformet.2021.108528",
        "falge2001energy": "10.1016/S0168-1923(00)00235-5",
        "poette2026benchmarking": "10.1038/s41598-026-39035-z",
        "reichstein2005separation": "10.1111/j.1365-2486.2005.001002.x",
    }
    bad = [k for k, doi in dois.items() if doi not in bib]
    add("R2", "HIGH", "corrected DOI metadata present", not bad, f"missing={bad}")
    add("R3", "HIGH", "Irvin/Falge title corrections applied",
        "FLUXNET-CH4} wetlands" in bib and "energy flux data sets}" in bib, "")
    add("R4", "HIGH", "du2024tsibench author list corrected",
        "Prakash, B. Aditya" in bib and "Wen, Qingsong" in bib, "")


def check_text_claims():
    texdir = ROOT / "DOUBLE_COLUMN_JOURNAL_PAPER"
    abstract = (texdir / "main.tex").read_text(encoding="utf-8")
    conc = (texdir / "sections/09_conclusion.tex").read_text(encoding="utf-8")
    add("C1", "HIGH", "abstract BRITS-vs-A4 claim present (not 'best forward-causal')",
        "retrospective BRITS imputer outperformed forward-causal ODA-GAIN (A4) by 0.07 to 0.25" in abstract
        and "best forward-causal learned models by 0.07 to 0.25" not in abstract, "")
    add("C2", "HIGH", "conclusion claim matches abstract direction",
        "retrospective BRITS imputer outperformed forward-causal ODA-GAIN (A4) by 0.07 to 0.25" in conc, "")
    sec5 = (texdir / "sections/05_experimental_setup.tex").read_text(encoding="utf-8")
    add("C3", "HIGH", "Table VI statistic explicitly defined as non-macro-NRMSE",
        "not" in sec5 and "macro-NRMSE of Eq." in sec5 and "site-wise scalar rescaling" in sec5, "")
    add("C4", "HIGH", "mixed-unit macro-RMSE ambiguity disclosed",
        "mixed physical units" in sec5, "")
    add("C5", "HIGH", "training/evaluation mask-generator difference disclosed",
        "Training/evaluation mask-distribution disclosure" in sec5, "")
    add("C6", "HIGH", "per-site sample sizes disclosed in text",
        "n=4" in (texdir / "sections/06_results.tex").read_text(encoding="utf-8"), "")
    add("C7", "HIGH", "Table I step-count provenance disclosed",
        "Provenance of step counts" in (texdir / "tables/tab01_site_summary.tex").read_text(encoding="utf-8"), "")
    add("C8", "MEDIUM", "Table III bolding rule defined",
        "Bold marks the lowest macro-NRMSE" in (texdir / "tables/tab03_primary_benchmark.tex").read_text(encoding="utf-8"))
    add("C9", "MEDIUM", "unused Figure 7 marked and excluded",
        (texdir / "supplementary/unused_figures/README.md").exists()
        and "UNUSED_FIGURE_7_budget_robustness.pdf" in
        (texdir / "supplementary/unused_figures/README.md").read_text(encoding="utf-8"), "")
    readme = re.sub(r"\s+", " ", (ROOT / "README.md").read_text(encoding="utf-8"))
    add("C10", "HIGH", "README method decomposition corrected",
        "2 ODA-GAIN arms (A1, A4) + 6 learned baselines" in readme
        and "8 ODA-GAIN ablation arms + 7 learned baselines" not in readme, "")
    add("C11", "HIGH", "README no longer calls the Markdown draft the source of record",
        "source of record" in readme and "FINAL_MANUSCRIPT_DRAFT_V2/MANUSCRIPT_FINAL.md` | Single-column source of record" not in readme, "")
    add("C12", "HIGH", "deprecated drafts are bannered",
        "DEPRECATED — NOT THE SOURCE OF RECORD" in
        (ROOT / "FINAL_MANUSCRIPT_DRAFT_V2/MANUSCRIPT_FINAL.md").read_text(encoding="utf-8"), "")


def check_stale_values():
    pats = ["DOUBLE_COLUMN_JOURNAL_PAPER/**/*.tex", "DOUBLE_COLUMN_JOURNAL_PAPER/**/*.md",
            "TABLE_RESULTS/**/*", "README.md", "SOURCE_OF_TRUTH.md",
            "experiments/*.py", "publication_build/*.py", "*.py"]
    problems = []
    for needle in ["0.0296", "0.0234", "0.0208", "0.0128", "0.1381", "0.0309", "6.59"]:
        for p in non_archive_files(pats, {".tex", ".md", ".csv", ".py", ".json"}):
            if p.name in {"verify_submission_readiness.py", "rebuild_cross_scenario_stats.py",
                          "rebuild_final_statistics.py"}:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if needle in txt and not super_seded_context(p, needle):
                problems.append(f"{rel(p)}:{needle}")
    add("X1", "HIGH", "no undisclosed stale value (0.0296/0.0234/0.0208/0.0128/0.1381/0.0309/6.59)",
        not problems, "; ".join(problems[:6]))

    # MDS coverage: the withdrawn 6.59% figure must not be reproducible from artifacts
    rows = list(csv.DictReader(open("results/mds_results.csv", encoding="utf-8")))
    tot = sum(int(r["total_missing_cells"]) for r in rows)
    unres = sum(int(r["unresolved"]) for r in rows)
    s2 = [r for r in rows if r["scenario"] == "S2"]
    s2_tot = sum(int(r["total_missing_cells"]) for r in s2)
    s2_unres = sum(int(r["unresolved"]) for r in s2)
    pct_all = 100.0 * unres / tot
    pct_s2 = 100.0 * s2_unres / s2_tot
    blob = "".join(Path(p).read_text(encoding="utf-8", errors="ignore")
                   for p in ["results/mds_results.csv", "src/baselines/mds.py"])
    reproducible = ("4008" in blob) or ("60816" in blob) or ("93.41" in blob)
    add("X2", "HIGH",
        "withdrawn 6.59% MDS figure is not reproducible; verified rates are 0.76%/3.82%",
        (not reproducible) and abs(pct_all - 0.76) < 0.01 and abs(pct_s2 - 3.82) < 0.01,
        f"overall={pct_all:.2f}% (unresolved {unres} of {tot}), S2={pct_s2:.2f}%")


def main():
    quiet = "--quiet" in sys.argv
    check_structure()
    check_tables()
    check_pdf_and_build()
    check_masks_and_ckpts()
    check_stats_regen()
    check_tests()
    check_references()
    check_text_claims()
    check_stale_values()

    fails = [r for r in RESULTS if r["status"] == "FAIL"]
    crit_high = [r for r in fails if r["category"] in ("CRITICAL", "HIGH")]
    warns = [r for r in RESULTS if r["status"] == "WARN"]

    print("=" * 78)
    print("ODA-GAIN SUBMISSION-READINESS VERIFICATION")
    print("=" * 78)
    if not quiet:
        for r in RESULTS:
            print(f"[{r['status']}] {r['id']:>4} ({r['category']:<8}) {r['desc']}"
                  + (f"  -- {r['detail']}" if r["detail"] else ""))
    print("-" * 78)
    print(f"checks: {len(RESULTS)}   pass: {len(RESULTS) - len(fails) - len(warns)}   "
          f"fail: {len(fails)}   warn: {len(warns)}")
    if fails:
        print("FAILURES:")
        for r in fails:
            print(f"  {r['id']} ({r['category']}): {r['desc']} -- {r['detail']}")
    print("-" * 78)
    print("RESULT:", "PASS — no CRITICAL/HIGH blockers" if not crit_high
          else f"FAIL — {len(crit_high)} CRITICAL/HIGH blocker(s)")

    report = ROOT / "audit_output" / "SUBMISSION_READINESS_REPORT.md"
    with open(report, "w", encoding="utf-8") as fh:
        fh.write("# Submission-readiness verification report\n\n")
        fh.write(f"Checks: {len(RESULTS)} | pass: {len(RESULTS) - len(fails) - len(warns)} | "
                 f"fail: {len(fails)} | warn: {len(warns)}\n\n")
        fh.write("| id | category | check | status | detail |\n|---|---|---|---|---|\n")
        for r in RESULTS:
            fh.write(f"| {r['id']} | {r['category']} | {r['desc']} | {r['status']} | "
                     f"{r['detail']} |\n")
    print(f"report written: {rel(report)}")
    return 0 if not crit_high else 1


if __name__ == "__main__":
    raise SystemExit(main())
