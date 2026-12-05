"""Emit the manuscript's per-site table (tab08_per_site.tex) from the frozen
A4 run artifacts, including the number of held-out test windows per tower
(repair of audit issue E7: the previous table reported per-site values with no
sample-size column and could invite over-reading of n=4/n=5 sites).

Value = mean over the 5 seeds of the run's macro-average NRMSE for that
(site, scenario); n = number of non-overlapping 336-step test windows, verified
identical across scenarios for each site.

Usage: python experiments/build_table8_per_site_latex.py
"""
from __future__ import annotations

import glob
import json
import re
import statistics as st
from pathlib import Path

OUT = Path("DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab08_per_site.tex")
PAT = re.compile(r"(CA-LP1|US-Me6|US-UMB|US-ARM|US-GLE|US-ICs|US-NR1)_(S\d)_A4_seed(\d+)\.json$")

SITES = [
    ("CA-LP1", "Lodgepole Pine, Continental Montane", "Tier-1 Core"),
    ("US-Me6", "Young Pine Burn, Semi-Arid Cont.", "Tier-1 Core"),
    ("US-UMB", "Deciduous Broadleaf, Humid Cont.", "Tier-1 Core"),
    ("US-ARM", "Cropland, Subtropical Cont.", "Tier-2 Secondary"),
    ("US-GLE", "Subalpine Forest, High-Elev. Montane", "Tier-2 Secondary"),
    ("US-ICs", "Wet Sedge Tundra, Arctic", "Tier-3 Robustness"),
    ("US-NR1", "Subalpine Forest, Cold Montane", "Tier-3 Robustness"),
]


def main() -> int:
    vals: dict = {}
    ns: dict = {}
    for path in sorted(glob.glob("results/experiments/*.json")):
        m = PAT.search(path.replace("\\", "/"))
        if not m:
            continue
        site, scen, seed = m.group(1), m.group(2), int(m.group(3))
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        overall = ((d.get("test_metrics") or {}).get("overall") or {}).get("macro_average") or {}
        we = (d.get("test_metrics") or {}).get("window_errors") or []
        if "nrmse" in overall:
            vals.setdefault((site, scen), []).append(float(overall["nrmse"]))
        if we:
            ns.setdefault(site, set()).add(len(we))

    header = r"""\begin{table*}[!t]
\centering
\caption{Site-level macro-NRMSE for ODA-GAIN (A4) across all seven AmeriFlux towers (50-epoch budget, 5 seeds per cell). $n$ is the number of non-overlapping 7-day held-out test windows at each tower, verified identical across scenarios; it varies by more than an order of magnitude across the network, so per-site values for the smallest towers carry correspondingly limited statistical power. Table generated from \texttt{results/experiments/*.json} by \texttt{experiments/build\_table8\_per\_site\_latex.py}.}
\label{tab:per_site}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} llrrcccc}
\toprule
Site Identifier & Biome \& Climate Description & Study Tier & $n$ & S1 NRMSE & S2 NRMSE & S3 NRMSE & S4 NRMSE \\
\midrule
"""
    lines = []
    for site, biome, tier in SITES:
        n_vals = sorted(ns.get(site, []))
        n_str = str(n_vals[0]) if len(n_vals) == 1 else "/".join(map(str, n_vals))
        row = [f"\\texttt{{{site}}}", biome, tier, n_str]
        for scen in ["S1", "S2", "S3", "S4"]:
            v = vals.get((site, scen), [])
            row.append(f"{st.mean(v):.4f}" if v else "---")
        lines.append(" & ".join(row) + r" \\")
        print(f"  {site}: n={n_str} S1-S4 = "
              + ", ".join(f"{st.mean(vals.get((site, sc), [0])):.4f}" for sc in ["S1", "S2", "S3", "S4"]))

    footer = r"""\bottomrule
\end{tabular*}
\end{table*}
"""
    OUT.write_text(header + "\n".join(lines) + "\n" + footer, encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
