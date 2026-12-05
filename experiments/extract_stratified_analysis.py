"""
Extraction script for Stratified Gap-Duration and Co-Missingness Depth Analyses.
Parses existing frozen production evaluation JSON files.
ZERO retraining or regeneration. Operates strictly on pre-computed evaluation results.
"""
import glob
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TIER_1_SITES = ["CA-LP1", "US-Me6", "US-UMB"]
DURATIONS = [">=6h", ">=12h", ">=24h", ">=72h", ">=168h"]
DEPTHS = ["depth_1", "depth_2", "depth_3_to_7"]


def extract_gap_duration_data():
    """Extracts macro NRMSE by gap duration for S2 and S3 across A4 and baselines."""
    records = []
    # Search in results/experiments for A4
    for site in TIER_1_SITES:
        for scen in ["S2", "S3"]:
            for seed in [1, 2, 3, 4, 5]:
                fpath = f"results/experiments/{site}_{scen}_A4_seed{seed}.json"
                if not os.path.exists(fpath):
                    continue
                with open(fpath, "r") as f:
                    data = json.load(f)
                by_dur = data["test_metrics"]["stratified"]["by_duration"]
                for dur in DURATIONS:
                    nrmse = by_dur[dur]["macro_average"]["nrmse"]
                    records.append({
                        "model": "ODA-GAIN (A4)",
                        "site": site,
                        "scenario": scen,
                        "seed": seed,
                        "duration": dur,
                        "nrmse": nrmse,
                    })

    df_dur = pd.DataFrame(records)
    summary_dur = df_dur.groupby(["model", "scenario", "duration"])["nrmse"].agg(["mean", "std"]).reset_index()
    return df_dur, summary_dur


def extract_co_missing_depth_data():
    """Extracts macro NRMSE by co-missingness depth for S4 across A4."""
    records = []
    for site in TIER_1_SITES:
        for seed in [1, 2, 3, 4, 5]:
            fpath = f"results/experiments/{site}_S4_A4_seed{seed}.json"
            if not os.path.exists(fpath):
                continue
            with open(fpath, "r") as f:
                data = json.load(f)
            by_dep = data["test_metrics"]["stratified"]["by_depth"]
            for dep in DEPTHS:
                nrmse = by_dep[dep]["macro_average"]["nrmse"]
                records.append({
                    "model": "ODA-GAIN (A4)",
                    "site": site,
                    "scenario": "S4",
                    "seed": seed,
                    "depth": dep,
                    "nrmse": nrmse,
                })

    df_dep = pd.DataFrame(records)
    summary_dep = df_dep.groupby(["model", "depth"])["nrmse"].agg(["mean", "std"]).reset_index()
    return df_dep, summary_dep


def plot_stratified_figures(summary_dur, summary_dep):
    os.makedirs("results/figures", exist_ok=True)

    # Figure 1: NRMSE vs Gap Duration
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    dur_labels = ["6h", "12h", "24h", "72h", "168h"]
    dur_order = [">=6h", ">=12h", ">=24h", ">=72h", ">=168h"]

    for scen, color, marker in [("S2", "#1f77b4", "o"), ("S3", "#ff7f0e", "s")]:
        sub = summary_dur[summary_dur["scenario"] == scen].set_index("duration").loc[dur_order]
        ax.plot(dur_labels, sub["mean"], marker=marker, linewidth=2, color=color, label=f"ODA-GAIN ({scen})")
        ax.fill_between(dur_labels, sub["mean"] - sub["std"], sub["mean"] + sub["std"], color=color, alpha=0.15)

    ax.set_title("ODA-GAIN Error Trajectory Across Gap Durations", fontsize=12, fontweight="bold")
    ax.set_xlabel("Outage Duration Threshold", fontsize=11)
    ax.set_ylabel("Macro NRMSE", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    fig_path1 = "results/figures/nrmse_vs_gap_duration.png"
    fig.savefig(fig_path1)
    plt.close(fig)
    print(f"Saved Gap Duration figure to {fig_path1}")

    # Figure 2: NRMSE vs Co-Missingness Depth
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
    dep_labels = ["1 Sensor", "2 Sensors", "3-7 Sensors"]
    dep_order = ["depth_1", "depth_2", "depth_3_to_7"]

    sub_dep = summary_dep.set_index("depth").loc[dep_order]
    ax.bar(dep_labels, sub_dep["mean"], yerr=sub_dep["std"], capsize=5, color="#2ca02c", alpha=0.85, edgecolor="black")
    ax.set_title("ODA-GAIN Resilience to Simultaneous Sensor Failures (S4)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Co-Missingness Depth", fontsize=11)
    ax.set_ylabel("Macro NRMSE", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    fig.tight_layout()
    fig_path2 = "results/figures/nrmse_vs_comissing_depth.png"
    fig.savefig(fig_path2)
    plt.close(fig)
    print(f"Saved Co-Missingness Depth figure to {fig_path2}")


def main():
    print("Extracting Stratified Evaluation Metrics from Frozen JSONs...")
    df_dur, sum_dur = extract_gap_duration_data()
    df_dep, sum_dep = extract_co_missing_depth_data()

    os.makedirs("results/tables", exist_ok=True)
    df_dur.to_csv("results/tables/stratified_gap_duration_raw.csv", index=False)
    sum_dur.to_csv("results/tables/stratified_gap_duration_summary.csv", index=False)

    df_dep.to_csv("results/tables/stratified_comissing_depth_raw.csv", index=False)
    sum_dep.to_csv("results/tables/stratified_comissing_depth_summary.csv", index=False)

    print("\n--- GAP DURATION SUMMARY (NRMSE) ---")
    print(sum_dur.to_string(index=False))

    print("\n--- CO-MISSINGNESS DEPTH SUMMARY (NRMSE) ---")
    print(sum_dep.to_string(index=False))

    plot_stratified_figures(sum_dur, sum_dep)


if __name__ == "__main__":
    main()
