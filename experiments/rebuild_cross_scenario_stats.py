"""Authoritative cross-scenario transfer statistics (repair of audit issues E1/E2).

Source of truth: results/cross_scenario/cross_scenario_<site>_seed<k>.csv
  one row per (train_scenario, test_scenario, site, model, seed, variable),
  including the 'macro_average' row = mean over the 7 target variables of the
  per-variable NRMSE (same normalisation as Tables III/IV/V/IX).

Outputs
-------
results/cross_scenario/cross_scenario_summary.csv   the 4x4 matrix + row/comparison statistics
results/cross_scenario/cross_scenario_summary.json  same, plus the full provenance metadata

Definitions used (stated explicitly so every number is traceable)
----------------------------------------------------------------
  matrix[tr][te]      = mean over the 15 Tier-1 cells (3 sites x 5 seeds) of macro-NRMSE
  sd[tr][te]          = sample standard deviation (ddof=1) over those 15 cells
  delta_cell          = NRMSE(tr -> te) - NRMSE(tr -> tr)   for the SAME (site, seed)
                        (a paired difference; negative => transferring to te is BETTER
                         than matched training on tr)
  row_mean_delta      = mean over the 45 off-diagonal cells of that row
  row_cells_better    = how many of those 45 cells beat the matched diagonal
  global_*            = over all 180 off-diagonal cells

NOTE ON THE PREVIOUS (UNREPRODUCIBLE) NUMBERS: the values +0.0296 / +0.0234 /
+0.0208 / +0.0128 and "+0.1381 maximum individual cell degradation" that appeared
in the manuscript and presentation builders are not produced by any frozen
artifact in this repository (neither results/cross_scenario nor
FINAL_AUDIT_OUTPUT/cross_scenario_corrected); both sources give
+0.2467 / -0.0453 / -0.0263 / -0.0886 for row_mean_delta and +0.4707 for the
largest individual cell delta. This script supersedes them.

Usage
-----
    python experiments/rebuild_cross_scenario_stats.py
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import statistics as st
from collections import defaultdict

SRC_GLOB = "results/cross_scenario/cross_scenario_*.csv"  # excludes cross_scenario_summary.csv
OUT_CSV = "results/cross_scenario/cross_scenario_summary.csv"
OUT_JSON = "results/cross_scenario/cross_scenario_summary.json"
SCENARIOS = ["S1", "S2", "S3", "S4"]
SITES = ["CA-LP1", "US-Me6", "US-UMB"]


def sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load():
    """(train, test) -> {(site, seed): macro-NRMSE}; plus the file inventory."""
    cells = defaultdict(dict)
    files = []
    for path in sorted(glob.glob(SRC_GLOB)):
        if os.path.basename(path) == os.path.basename(OUT_CSV):
            continue  # never read our own output back in
        files.append({"path": path, "sha256": sha256(path)})
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["variable"] != "macro_average":
                    continue
                if row["model"] != "A4":
                    continue
                key = (row["train_scenario"], row["test_scenario"])
                cells[key][(row["site"], int(row["seed"]))] = float(row["NRMSE"])
    return cells, files


def main() -> int:
    cells, files = load()
    if not cells:
        raise SystemExit("No cross-scenario results found.")

    n_cells = {len(v) for v in cells.values()}
    print(f"source files: {len(files)}   cells per matrix entry: {sorted(n_cells)}")
    if n_cells != {15}:
        print("WARNING: expected exactly 15 cells (3 sites x 5 seeds) per matrix entry.")

    matrix, sd = {}, {}
    for tr in SCENARIOS:
        for te in SCENARIOS:
            vals = list(cells[(tr, te)].values())
            matrix[(tr, te)] = st.mean(vals)
            sd[(tr, te)] = st.stdev(vals) if len(vals) > 1 else 0.0

    rows = []
    row_stats = {}
    for tr in SCENARIOS:
        deltas, better, total = [], 0, 0
        for te in SCENARIOS:
            if te == tr:
                continue
            for k, v in cells[(tr, te)].items():
                d = v - cells[(tr, tr)][k]
                deltas.append(d)
                total += 1
                if d < 0:
                    better += 1
        row_stats[tr] = {
            "mean_delta": st.mean(deltas),
            "median_delta": st.median(deltas),
            "min_delta": min(deltas),
            "max_delta": max(deltas),
            "cells_better": better,
            "cells_total": total,
        }
        best_te = min(SCENARIOS, key=lambda te: matrix[(tr, te)])
        row_stats[tr]["min_error_regime"] = best_te
        row_stats[tr]["diagonal_is_min"] = (best_te == tr)

    # ---- per (train, test) pair cell counts and extremes ---------------------
    pair_stats = {}
    for tr in SCENARIOS:
        for te in SCENARIOS:
            if te == tr:
                continue
            cells_d = [(k, cells[(tr, te)][k] - cells[(tr, tr)][k])
                       for k in sorted(cells[(tr, tr)])]
            better = sum(1 for _, d in cells_d if d < 0)
            worse = sum(1 for _, d in cells_d if d > 0)
            extremes = sorted(cells_d, key=lambda kv: kv[1])
            pair_stats[f"{tr}->{te}"] = {
                "n_cells": len(cells_d),
                "cells_better_than_matched": better,
                "cells_worse_than_matched": worse,
                "cells_equal": len(cells_d) - better - worse,
                "mean_delta": st.mean([d for _, d in cells_d]),
                "min_delta": extremes[0][1],
                "min_delta_cell": f"{extremes[0][0][0]} seed{extremes[0][0][1]}",
                "max_delta": extremes[-1][1],
                "max_delta_cell": f"{extremes[-1][0][0]} seed{extremes[-1][0][1]}",
            }

    all_deltas = []
    for tr in SCENARIOS:
        for te in SCENARIOS:
            if te == tr:
                continue
            all_deltas += [cells[(tr, te)][k] - cells[(tr, tr)][k] for k in cells[(tr, tr)]]
    global_stats = {
        "mean_delta": st.mean(all_deltas),
        "median_delta": st.median(all_deltas),
        "min_delta": min(all_deltas),
        "max_delta": max(all_deltas),
        "mean_abs_delta": st.mean([abs(x) for x in all_deltas]),
        "cells_total": len(all_deltas),
    }

    # ---- write the table CSV -------------------------------------------------
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Training Scenario"] +
                   [f"Test {te} (macro-NRMSE mean)" for te in SCENARIOS] +
                   [f"Test {te} (sd)" for te in SCENARIOS] +
                   ["Row mean delta vs matched diagonal",
                    "Row median delta",
                    "Cells beating matched diagonal",
                    "Minimum-error evaluation regime",
                    "Diagonal is minimum"])
        for tr in SCENARIOS:
            rs = row_stats[tr]
            w.writerow([tr] +
                       [f"{matrix[(tr, te)]:.4f}" for te in SCENARIOS] +
                       [f"{sd[(tr, te)]:.4f}" for te in SCENARIOS] +
                       [f"{rs['mean_delta']:+.4f}", f"{rs['median_delta']:+.4f}",
                        f"{rs['cells_better']}/{rs['cells_total']}",
                        rs["min_error_regime"], str(rs["diagonal_is_min"])])

    payload = {
        "generated_by": "experiments/rebuild_cross_scenario_stats.py",
        "source_files": files,
        "n_cells_per_matrix_entry": sorted(n_cells),
        "definition": {
            "matrix": "mean macro-NRMSE over 15 Tier-1 cells (3 sites x 5 seeds)",
            "sd": "sample sd (ddof=1) over the same 15 cells",
            "delta_cell": "NRMSE(train->test) - NRMSE(train->train) for the same (site, seed); "
                          "negative => cross-scenario transfer beats matched training",
            "row_mean_delta": "mean over the 45 off-diagonal cells of that training row",
            "global": "over all 180 off-diagonal cells",
        },
        "matrix": {f"{tr}->{te}": round(matrix[(tr, te)], 6) for tr in SCENARIOS for te in SCENARIOS},
        "sd": {f"{tr}->{te}": round(sd[(tr, te)], 6) for tr in SCENARIOS for te in SCENARIOS},
        "row_stats": {k: {kk: (round(vv, 6) if isinstance(vv, float) else vv)
                          for kk, vv in v.items()} for k, v in row_stats.items()},
        "pair_stats": pair_stats,
        "global_stats": {k: (round(v, 6) if isinstance(v, float) else v)
                         for k, v in global_stats.items()},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"\nwrote {OUT_CSV}\nwrote {OUT_JSON}\n")
    header = f"{'TRAIN':<6}" + "".join(f"{'->' + te:<12}" for te in SCENARIOS) + \
             f"{'mean delta':>12}{'cells better':>14}{'min regime':>12}"
    print(header)
    for tr in SCENARIOS:
        rs = row_stats[tr]
        better = f"{rs['cells_better']}/{rs['cells_total']}"
        print(f"{tr:<6}" + "".join(f"{matrix[(tr, te)]:<12.4f}" for te in SCENARIOS) +
              f"{rs['mean_delta']:>+12.4f}{better:>14}{rs['min_error_regime']:>12}")
    print(f"\nglobal over 180 off-diagonal cells: mean={global_stats['mean_delta']:+.4f} "
          f"median={global_stats['median_delta']:+.4f} min={global_stats['min_delta']:+.4f} "
          f"max={global_stats['max_delta']:+.4f}")
    print("diagonal is the minimum in how many rows:",
          sum(1 for tr in SCENARIOS if row_stats[tr]["diagonal_is_min"]), "of 4")
    print("\nper-pair cell evidence (delta = test - matched diagonal; negative = transfer better):")
    for key, ps in pair_stats.items():
        print(f"  {key}: better {ps['cells_better_than_matched']}/{ps['n_cells']}, "
              f"worse {ps['cells_worse_than_matched']}/{ps['n_cells']}, "
              f"mean {ps['mean_delta']:+.4f}, min {ps['min_delta']:+.4f} ({ps['min_delta_cell']}), "
              f"max {ps['max_delta']:+.4f} ({ps['max_delta_cell']})")
    n_better_global = sum(1 for tr in SCENARIOS for te in SCENARIOS if te != tr
                          for k in cells[(tr, tr)]
                          if cells[(tr, te)][k] < cells[(tr, tr)][k])
    print(f"\ncells beating matched diagonal (global): {n_better_global}/180")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
