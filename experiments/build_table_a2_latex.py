"""Emit the manuscript's Table VI (tabA2_statistics.tex) directly from the
authoritative statistical CSV (FINAL_STATISTICAL_RESULTS_50E.csv), so the
LaTeX table can never drift from the recomputed statistics again.

The reported index `mean_diff_normR` is defined in
experiments/rebuild_final_statistics.py: a site-standardised, window-pooled
residual-difference index (NOT the per-variable macro-NRMSE of Tables III/IV/V).
Only its sign and significance are interpretable.

Usage:
    python experiments/build_table_a2_latex.py
"""
from __future__ import annotations

import csv
from pathlib import Path

SRC = Path("FINAL_STATISTICAL_RESULTS_50E.csv")
OUT = Path("DOUBLE_COLUMN_JOURNAL_PAPER/tables/tabA2_statistics.tex")

HEADER = r"""\begin{table*}[!t]
\centering
\caption{Hierarchical site-clustered bootstrap inference for ODA-GAIN (A4) vs.\ each comparator (10,000 replicates; percentile interval and percentile $p$-value from the same bootstrap distribution; ``Sig.'' = significant after Holm--Bonferroni at FWER $= 0.05$). ``Mean Diff normR'' is the site-standardised window-pooled residual-difference index of Section~\ref{sec:results}, not the per-variable macro-NRMSE of Tables~\ref{tab:primary_benchmark}--\ref{tab:loso}; positive = ODA-GAIN better (sign convention: comparator $-$ A4). SAITS/CSDI rows involve the inconclusive baselines of Table~\ref{tab:primary_benchmark}.}
\label{tab:statistics_clustered}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} llcccccc}
\toprule
Scenario & Comparator & Mean Diff normR & 95\% CI & Bootstrap $p$ & Holm $\alpha$ & Cohen $d$ & Sig. \\
\midrule
"""

FOOTER = r"""\bottomrule
\end{tabular*}
\vspace{1mm}
\raggedright
\footnotesize{\textit{Definition of the reported index:} the per-window statistic is the pooled residual RMSE over all seven target variables of a window (mixed physical units), averaged across the five seeds per physical window; the paired difference is comparator $-$ A4 divided by the mean-over-variables training-split standard deviation of the site. Only the sign and the significance of this index are interpretable; its magnitude is not a macro-NRMSE and must not be compared numerically with Tables~\ref{tab:primary_benchmark}--\ref{tab:loso}.}
\end{table*}
"""


def fmt_p(p: float) -> str:
    return "< 0.0001" if p == 0.0 else f"{p:.4f}"


def main() -> int:
    rows = []
    with SRC.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    assert len(rows) == 28, f"expected 28 rows, found {len(rows)}"

    lines = []
    prev_scen = None
    for r in rows:
        scen = r["scenario"]
        if prev_scen is not None and scen != prev_scen:
            lines.append(r"\midrule")
        prev_scen = scen
        comp = r["baseline"].replace("_", r"\_")
        md = f"{float(r['mean_diff_normR']):+.4f}".replace("+", "+").replace("-", "$-$")
        lo = f"{float(r['ci_95_normR_low']):+.4f}".replace("-", "$-$")
        hi = f"{float(r['ci_95_normR_high']):+.4f}".replace("-", "$-$")
        p = fmt_p(float(r["bootstrap_p"]))
        alpha = f"{float(r['holm_bonferroni_alpha']):.4f}"
        d = f"{float(r['cohens_d']):+.4f}".replace("-", "$-$")
        sig = "YES" if r["significant_05"].strip().lower() == "true" else "No"
        lines.append(f"{scen} & {comp} & {md} & [{lo}, {hi}] & {p} & {alpha} & {d} & {sig} \\\\")

    OUT.write_text(HEADER + "\n".join(lines) + "\n" + FOOTER, encoding="utf-8")
    print(f"Wrote {OUT} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
