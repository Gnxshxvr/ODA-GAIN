"""Generate Table VI (tabA2_statistics.tex) from FINAL_STATISTICAL_RESULTS_50E_NRMSE.csv."""
import pandas as pd

df = pd.read_csv("FINAL_STATISTICAL_RESULTS_50E_NRMSE.csv")

def fmt_signed(val):
    return f"+{val:.4f}" if val >= 0 else f"$-${abs(val):.4f}"

def fmt_p(val):
    if val < 0.0001:
        return "$<$ 0.0001"
    return f"{val:.4f}"

lines = [
    r"\begin{table*}[!t]",
    r"\centering",
    r"\caption{Hierarchical site-clustered bootstrap inference for ODA-GAIN (A4) vs.\ each comparator on per-window macro-NRMSE (10,000 replicates; percentile interval and $p$-value from the identical hierarchical scheme; ``Sig.'' = significant after Holm--Bonferroni at FWER $= 0.05$). Positive Mean Diff macro-NRMSE indicates ODA-GAIN (A4) has lower error (sign convention: comparator $-$ A4). SAITS/CSDI rows involve the inconclusive baselines of Table~\ref{tab:primary_benchmark}.}",
    r"\label{tab:statistics_clustered}",
    r"\footnotesize",
    r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} llcccccc}",
    r"\toprule",
    r"Scenario & Comparator & Mean Diff macro-NRMSE & 95\% CI & Bootstrap $p$ & Holm $\alpha$ & Cohen $d$ & Sig. \\",
    r"\midrule",
]

for i, scen in enumerate(["S1", "S2", "S3", "S4"]):
    sub = df[df["scenario"] == scen]
    for _, r in sub.iterrows():
        sig_str = "YES" if r["significant_05"] else "No"
        ci_str = f"[{fmt_signed(r['ci_95_low'])}, {fmt_signed(r['ci_95_high'])}]"
        line = (
            f"{r['scenario']} & {r['baseline']} & {fmt_signed(r['mean_diff_macro_NRMSE'])} & "
            f"{ci_str} & {fmt_p(r['bootstrap_p'])} & {r['holm_bonferroni_alpha']:.4f} & "
            f"{fmt_signed(r['cohens_d'])} & {sig_str} \\\\"
        )
        lines.append(line)
    if i < 3:
        lines.append(r"\midrule")

lines.extend([
    r"\bottomrule",
    r"\end{tabular*}",
    r"\vspace{1mm}",
    r"\raggedright",
    r"\footnotesize{\textit{Definition of the reported metric:} for each physical window we compute per-variable RMSE normalised by $\sigma_{j,\text{train}}$ and average over variables with masked cells in that window, average the five per-seed vectors element-wise per physical window, and form the paired difference $d_w = \text{macro-NRMSE}_w(\text{comparator}) - \text{macro-NRMSE}_w(\text{A4})$. Generated from \texttt{FINAL\_STATISTICAL\_RESULTS\_50E\_NRMSE.csv} by \texttt{experiments/build\_table\_a2\_nrmse\_latex.py}.}",
    r"\end{table*}",
])

out_path = "DOUBLE_COLUMN_JOURNAL_PAPER/tables/tabA2_statistics.tex"
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"Wrote {out_path} ({len(df)} rows)")
