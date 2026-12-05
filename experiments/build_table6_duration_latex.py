"""Emit the manuscript's duration-stratified Table (tab06_duration_stratified.tex)
from the frozen run artifacts (results/experiments/*.json), so every cell is
traceable and rounding is exact (repair of audit issue E13: the previous table
printed 0.6411 where the exact 15-cell mean is 0.6411533 -> 0.6412).

Each artifact stores per-run macro_average NRMSE stratified by outage duration.
Cell value = mean over the 15 Tier-1 cells (3 sites x 5 seeds), rounded to 4 dp.

Usage: python experiments/build_table6_duration_latex.py
"""
from __future__ import annotations

import glob
import json
import re
import statistics as st
from pathlib import Path

OUT = Path("DOUBLE_COLUMN_JOURNAL_PAPER/tables/tab06_duration_stratified.tex")
THRESHOLDS = [">=6h", ">=12h", ">=24h", ">=72h", ">=168h"]
PAT = re.compile(r"(CA-LP1|US-Me6|US-UMB)_(S\d)_(A1|A4)_seed(\d+)\.json$")


def collect() -> dict:
    cells = {}
    for path in sorted(glob.glob("results/experiments/*.json")):
        m = PAT.search(path.replace("\\", "/"))
        if not m:
            continue
        site, scen, arm, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        strat = (d.get("test_metrics") or {}).get("stratified") or {}
        by_dur = strat.get("by_duration") or {}
        for thr in THRESHOLDS:
            macro = (by_dur.get(thr) or {}).get("macro_average")
            if macro and "nrmse" in macro:
                cells.setdefault((scen, arm, thr), {})[(site, seed)] = float(macro["nrmse"])
    return cells


def main() -> int:
    cells = collect()
    header = r"""\begin{table*}[!t]
\centering
\caption{Duration-stratified macro-NRMSE for Arms A1 and A4 at 50 epochs ($n=15$ cells per entry: 3 Tier-1 sites $\times$ 5 seeds). Each entry is the mean over the 15 cells of the per-run macro-average NRMSE restricted to missing blocks at least as long as the column threshold; per-variable RMSE is normalised by that variable's training-split standard deviation before averaging (Eq.~\eqref{eq:nrmse}). Generated from \texttt{results/experiments/*.json} by \texttt{experiments/build\_table6\_duration\_latex.py}.}
\label{tab:duration_stratified}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} lcccccc}
\toprule
Scenario & Evaluated Arm & $\ge 6$\,h & $\ge 12$\,h & $\ge 24$\,h & $\ge 72$\,h & $\ge 168$\,h \\
\midrule
"""
    lines = []
    for scen in ["S2", "S3", "S4"]:
        for arm in ["A4", "A1"]:
            cellsrow = []
            for thr in THRESHOLDS:
                vals = [v for v in cells.get((scen, arm, thr), {}).values() if v == v]  # NaN = stratum absent
                if not vals:
                    cellsrow.append("---")
                else:
                    cellsrow.append(f"{st.mean(vals):.4f}")
            lines.append(
                f"\\textbf{{{scen}}} & \\textbf{{{arm}}} & " + " & ".join(cellsrow) + r" \\")
    footer = r"""\bottomrule
\end{tabular*}
\vspace{1mm}
\raggedright
\footnotesize{\textit{Note on S1 Exclusion:} In scenario S1 (random missingness), missing gaps are predominantly 0.5-hour isolated singletons. Stratified filters $\ge 6$\,h yield degenerate metrics across all thresholds. S1 is therefore quarantined from duration-stratified aggregation.}
\end{table*}
"""
    OUT.write_text(header + "\n".join(lines) + "\n" + footer, encoding="utf-8")
    print(f"Wrote {OUT}")
    for scen in ["S2", "S3", "S4"]:
        for arm in ["A4", "A1"]:
            vals = {thr: (f"{st.mean(cells[(scen, arm, thr)].values()):.6f}"
                          if (scen, arm, thr) in cells else "--") for thr in THRESHOLDS}
            print(f"  {scen} {arm}: {vals}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
