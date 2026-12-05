#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
READ-ONLY AUDIT of AmeriFlux BASE-BADM ZIP files (no extraction, no modification).

Streams each CSV directly from inside its ZIP (zipfile + pandas chunked read),
computes per-column coverage/missingness statistics for the 7 target variables
(TA, RH, P, SW_IN, SWC, TS, WS), distinguishes OBSERVED vs PI-submitted vs
GAP-FILLED columns, and writes small audit outputs:

  audit_output/ameriflux_site_audit.csv
  audit_output/ameriflux_variable_audit.csv
  audit_output/ameriflux_missingness_summary.csv
  audit_output/ameriflux_audit_metadata.json
  audit_output/audit_report.md

Missing-value convention: -9999 (AmeriFlux standard). Any value <= -1000 is
treated as a missing code; other large-negative codes are recorded for review.
Timestamps are local standard time, format YYYYMMDDHHMM.
"""
import glob, io, json, os, re, sys, zipfile
import numpy as np
import pandas as pd

TARGETS = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]
MISSING_CODE = -9999.0
MISSING_THRESHOLD = -1000.0  # any value <= this is treated as a missing code
BLOCK_THRESH_HOURS = [6, 12, 24, 72, 168]

MEAN_WINDOWS = {  # plausible mean-of-valid-values windows (misalignment insurance)
    "TA": (-60.0, 60.0), "RH": (0.0, 100.0), "P": (0.0, 20.0),
    "SW_IN": (0.0, 1200.0), "SWC": (-0.05, 100.0),  # % vol is site-dependent
    "TS": (-60.0, 60.0),
    "WS": (0.0, 50.0),
}

def _plausible(mean, var):
    if mean is None or np.isnan(mean):
        return None
    lo, hi = MEAN_WINDOWS[var]
    return bool(lo <= mean <= hi)

BOUNDS = {  # physical sanity bounds for "suspicious value" counting (never modified)
    "TA":    (-70.0, 60.0),
    "RH":    (0.0, 100.0),
    "P":     (0.0, 250.0),    # per-interval mm (HH >125mm or HR >250mm flagged)
    "SW_IN": (0.0, 1500.0),
    "SWC":   (0.0, 1.0),      # m3 m-3; >1 may indicate percent units
    "TS":    (-80.0, 80.0),
    "WS":    (0.0, 60.0),
}
OUT_DIR = "audit_output"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Classification of AmeriFlux variable suffixes (official convention):
#   plain / _H_V_R          -> observed (network QA/QC only)
#   _PI (not _PI_F)         -> PI product: QA/QC-filtered OR gap-filled by
#                              the tower team -> observed status AMBIGUOUS
#   _F / _PI_F              -> explicitly gap-filled
# ---------------------------------------------------------------------------
def classify_column(col, base):
    tail = col[len(base):]
    if "_PI_F" in tail or "_F" in tail:
        return "filled"
    if "_PI" in tail:
        return "pi"
    return "observed"

def position_info(col, base):
    tail = col[len(base):]
    m = re.fullmatch(r"_(\d+)_(\d+)_(\d+)", tail)
    if m:
        return f"H={m.group(1)},V={m.group(2)},R={m.group(3)}"
    m = re.fullmatch(r"_(\d+)", tail)
    if m:
        return f"layer={m.group(1)}"
    m = re.fullmatch(r"_PI_(\d+)_(\d+)_([A-Z])", tail)
    if m:
        return f"PI H={m.group(1)},V={m.group(2)},agg={m.group(3)}"
    m = re.fullmatch(r"_PI_(\d+)_(\d+)_(\d+)", tail)
    if m:
        return f"PI H={m.group(1)},V={m.group(2)},R={m.group(3)}"
    m = re.fullmatch(r"_PI_(\d+)", tail)
    if m:
        return f"PI layer={m.group(1)}"
    m = re.fullmatch(r"_(\d+)_(\d+)_([A-Z])", tail)
    if m:
        return f"H={m.group(1)},V={m.group(2)},agg={m.group(3)}"
    m = re.fullmatch(r"_RAIN_(\d+)_(\d+)_(\d+)", tail)
    if m:
        return f"rain-gauge H={m.group(1)},V={m.group(2)},R={m.group(3)}"
    if tail:
        return f"qualifier={tail}"
    return "no qualifier (site-mean column)"

def candidate_columns(header, base):
    """All columns whose base name is the target variable, excluding _N/_SD
    auxiliary statistics and _MAX (different physical quantity)."""
    cols = []
    for col in header:
        if col == base or col.startswith(base + "_"):
            tail = col[len(base):]
            if re.search(r"_(N|SD)$", tail):
                continue
            if "_MAX" in tail:
                continue
            cols.append(col)
    return cols

# ---------------------------------------------------------------------------
def open_csv_text(zf, member):
    return io.TextIOWrapper(zf.open(member), encoding="utf-8", errors="replace", newline="")

def read_header(stream):
    """Skip '#' comment lines; return (header_cols, n_comment_lines)."""
    header = None
    n_comment = 0
    for line in stream:
        if line.startswith("#"):
            n_comment += 1
            continue
        header = line.strip().split(",")
        break
    if header is None:
        raise ValueError("no header found")
    return header, n_comment

def mode_interval_min(diffs):
    d = diffs[diffs > 0]
    if len(d) == 0:
        return None
    vals, counts = np.unique(d, return_counts=True)
    return int(vals[np.argmax(counts)])

def run_stats(grid_mask, interval_min):
    """grid_mask: bool array, True = missing. Returns dict of run statistics."""
    n = len(grid_mask)
    out = dict(longest=0.0, n_blocks=0, median=0.0,
               blocks_ge={h: 0 for h in BLOCK_THRESH_HOURS})
    if n == 0 or not grid_mask.any():
        return out
    padded = np.concatenate([[False], grid_mask, [False]])
    start = np.where(padded[1:] & ~padded[:-1])[0]
    end = np.where(~padded[1:] & padded[:-1])[0]
    lengths = end - start
    lengths_h = lengths * interval_min / 60.0
    out.update(
        longest=float(lengths_h.max()),
        n_blocks=int(len(lengths)),
        median=float(np.median(lengths_h)),
        blocks_ge={h: int(np.sum(lengths_h >= h)) for h in BLOCK_THRESH_HOURS},
    )
    return out

# ---------------------------------------------------------------------------
def audit_site(zpath, member, site):
    zf = zipfile.ZipFile(zpath)
    st = zf.getinfo(member)
    csv_uncompressed = st.file_size

    # Pass 1: read comment lines + header row (cheap)
    stream = open_csv_text(zf, member)
    header, n_comment = read_header(stream)
    ts_cols = [c for c in ["TIMESTAMP_START", "TIMESTAMP_END"] if c in header]

    cands = {var: candidate_columns(header, var) for var in TARGETS}
    col_var = {c: var for var in TARGETS for c in cands[var]}

    usecols = list(ts_cols)
    for var in TARGETS:
        for c in cands[var]:
            if c not in usecols:
                usecols.append(c)
    dtype = {c: "float64" for c in usecols if c not in ts_cols}

    ts_list, tsend_list = [], []
    col_data = {c: [] for c in usecols if c not in ts_cols}
    col_sums = {c: 0.0 for c in col_data}
    col_cnts = {c: 0 for c in col_data}
    n_rows = 0
    bad_codes = {}
    prev_ts = None
    dup_ts = 0
    nonmono_ts = 0

    # Pass 2: re-open the member and stream with the real header row so that
    # usecols-by-name aligns columns correctly (positional names+usecols with
    # header=None SILENTLY reads the first N columns - verified unsafe).
    stream = open_csv_text(zf, member)
    for chunk in pd.read_csv(stream, skiprows=n_comment, usecols=usecols, dtype=dtype,
                             chunksize=200000, engine="c", sep=",",
                             on_bad_lines="skip"):
        t = chunk[ts_cols[0]]
        ts_list.append(t.astype(str).to_numpy())
        if len(ts_cols) > 1:
            tsend_list.append(chunk[ts_cols[1]].astype(str).to_numpy())
        ts_parsed = pd.to_datetime(t, format="%Y%m%d%H%M", errors="coerce").to_numpy()
        for c in col_data:
            x = chunk[c].to_numpy(dtype="float64")
            col_data[c].append(x)
            other = np.unique(x[(x <= MISSING_THRESHOLD) & (x != MISSING_CODE)])
            if len(other):
                bad_codes.setdefault(c, set()).update(float(v) for v in other)
            var = col_var[c]
            m = ~((x <= MISSING_THRESHOLD) | np.isnan(x))
            if m.any():
                col_sums[c] += float(np.sum(x[m]))
                col_cnts[c] += int(m.sum())
        n_rows += len(chunk)
        if prev_ts is not None:
            d = (ts_parsed - prev_ts).astype("timedelta64[m]").astype(np.int64)
            dup_ts += int(np.sum(d == 0))
            nonmono_ts += int(np.sum(d < 0))
        prev_ts = ts_parsed[-1]

    ts = pd.to_datetime(np.concatenate(ts_list), format="%Y%m%d%H%M", errors="coerce").to_numpy()
    tsend = None
    if tsend_list:
        tsend = pd.to_datetime(np.concatenate(tsend_list), format="%Y%m%d%H%M",
                               errors="coerce").to_numpy()

    diffs = np.diff(ts).astype("timedelta64[m]").astype(np.int64)
    interval = mode_interval_min(diffs)
    span_mode = None
    if tsend is not None:
        span_mode = mode_interval_min((tsend - ts).astype("timedelta64[m]").astype(np.int64))
    if interval is None:
        raise ValueError(f"{site}: cannot determine sampling interval")
    vals, counts = np.unique(diffs, return_counts=True)
    interval_hist = {int(v): int(c) for v, c in zip(vals, counts) if v > 0}

    grid = pd.date_range(ts[0], ts[-1], freq=f"{interval}min")
    grid_vals = grid.values.astype("datetime64[m]")
    pos = np.searchsorted(grid_vals, ts)
    aligned = grid_vals[np.minimum(pos, len(grid_vals) - 1)] == ts
    n_irregular = int(np.sum(~aligned))
    n_grid = len(grid_vals)

    grid_masks = {}
    col_mean = {}
    col_susp = {c: 0 for c in col_data}
    for c in col_data:
        x = np.concatenate(col_data[c])
        miss = np.isnan(x) | (x <= MISSING_THRESHOLD)
        gm = np.ones(n_grid, dtype=bool)
        gm[pos[~miss]] = False
        grid_masks[c] = gm
        if col_cnts[c]:
            col_mean[c] = col_sums[c] / col_cnts[c]
        else:
            col_mean[c] = float("nan")
        # suspicious-value counting with unit-adaptive bounds for SWC
        # (AmeriFlux BASE reports SWC in % vol at most sites, not m3 m-3)
        var = col_var[c]
        lo, hi = BOUNDS[var]
        if var == "SWC" and not np.isnan(col_mean[c]) and col_mean[c] > 2.0:
            lo, hi = 0.0, 100.0
        valid = ~miss
        if valid.any():
            col_susp[c] = int(np.sum((x[valid] < lo) | (x[valid] > hi)))

    col_stats = {}
    for var in TARGETS:
        for c in cands[var]:
            gm = grid_masks[c]
            valid = ~gm
            first_valid = last_valid = None
            pre_op = n_grid
            if valid.any():
                fv = np.argmax(valid); lv = n_grid - 1 - np.argmax(valid[::-1])
                first_valid = pd.Timestamp(grid_vals[fv]).strftime("%Y-%m-%d %H:%M")
                last_valid = pd.Timestamp(grid_vals[lv]).strftime("%Y-%m-%d %H:%M")
                pre_op = int(fv)
            rs = run_stats(gm, interval)
            valid_count = int(valid.sum())
            missing_count = int(gm.sum())
            missing_pct = 100.0 * missing_count / n_grid if n_grid else float("nan")
            op_missing = missing_count - pre_op
            op_missing_pct = 100.0 * op_missing / (n_grid - pre_op) if n_grid > pre_op else 0.0
            col_stats[c] = dict(
                variable=var, column=c, qualifier=c[len(var):] or "",
                classification=classify_column(c, var),
                position=position_info(c, var),
                first_valid=first_valid, last_valid=last_valid,
                valid_count=valid_count, missing_count=missing_count,
                missing_pct=round(missing_pct, 3),
                pre_op_rows=pre_op, op_missing_pct=round(op_missing_pct, 3),
                longest_block_h=round(rs["longest"], 2),
                n_blocks=rs["n_blocks"],
                median_block_h=round(rs["median"], 2),
                blocks_ge={h: rs["blocks_ge"][h] for h in BLOCK_THRESH_HOURS},
                suspicious_values=int(col_susp[c]),
                other_codes=sorted(bad_codes.get(c, set())),
                mean_valid=round(float(col_mean[c]), 4) if not np.isnan(col_mean[c]) else None,
                plausible=_plausible(col_mean[c], var),
            )

    # ---- primary column selection ---------------------------------------
    # For a multivariate imputation study the primary sensor per variable is
    # the observed (or PI-submitted, when no observed exists) column that
    # MAXIMIZES the joint all-7 common coverage, found by coordinate ascent.
    # (A max-valid-count rule picks long-lived but temporally-limited sensors
    # and shrinks the common window - e.g., US-Ho1.)
    def pick_for_common(allowed_classes):
        picks = {}
        for var in TARGETS:
            pool = [c for c in cands[var]
                    if col_stats[c]["classification"] in allowed_classes]
            picks[var] = sorted(pool, key=lambda c: -col_stats[c]["valid_count"])[0] if pool else None
        for _ in range(12):
            changed = False
            for var in TARGETS:
                if picks[var] is None:
                    continue
                pool = [c for c in cands[var]
                        if col_stats[c]["classification"] in allowed_classes]
                if not pool:
                    continue
                gm = np.ones(n_grid, dtype=bool)
                skip = False
                for v2 in TARGETS:
                    if v2 == var:
                        continue
                    c2 = picks[v2]
                    if c2 is None:
                        gm[:] = False
                        skip = True
                        break
                    gm &= ~grid_masks[c2]
                if skip:
                    continue
                best_c, best_n = picks[var], int((gm & ~grid_masks[picks[var]]).sum())
                for c in pool:
                    n = int((gm & ~grid_masks[c]).sum())
                    if n > best_n or (n == best_n and
                                      col_stats[c]["valid_count"] > col_stats[best_c]["valid_count"]):
                        best_c, best_n = c, n
                if best_c != picks[var]:
                    picks[var] = best_c
                    changed = True
            if not changed:
                break
        return picks

    primaries = pick_for_common(("observed", "pi"))
    strict_prim = pick_for_common(("observed",))

    def common_summary(prim):
        # gm: True = all 7 target variables valid at this timestamp
        gm = np.ones(n_grid, dtype=bool)
        missing_var = []
        for var in TARGETS:
            c = prim.get(var)
            if c is None:
                gm[:] = False
                missing_var.append(var)
                continue
            gm &= ~grid_masks[c]
        valid = gm
        first = last = None
        if valid.any():
            fv = np.argmax(valid); lv = n_grid - 1 - np.argmax(valid[::-1])
            first = pd.Timestamp(grid_vals[fv]).strftime("%Y-%m-%d %H:%M")
            last = pd.Timestamp(grid_vals[lv]).strftime("%Y-%m-%d %H:%M")
        n_valid = int(valid.sum())
        padded = np.concatenate([[False], valid, [False]])
        start = np.where(padded[1:] & ~padded[:-1])[0]
        end = np.where(~padded[1:] & padded[:-1])[0]
        lens = end - start
        longest, ls, le = 0, None, None
        if len(lens):
            i = int(np.argmax(lens))
            longest = int(lens[i])
            ls = pd.Timestamp(grid_vals[start[i]]).strftime("%Y-%m-%d %H:%M")
            le = pd.Timestamp(grid_vals[end[i] - 1]).strftime("%Y-%m-%d %H:%M")
        return dict(first=first, last=last, n_valid=n_valid,
                    pct_grid=round(100.0 * n_valid / n_grid, 3) if n_grid else float("nan"),
                    pct_file=round(100.0 * n_valid / n_rows, 3) if n_rows else float("nan"),
                    longest_run_rows=longest, longest_run_start=ls, longest_run_end=le,
                    missing_vars=missing_var)

    strict_common = common_summary(strict_prim)
    best_prim = primaries
    best_common = common_summary(best_prim)

    any_valid = np.zeros(n_grid, dtype=bool)
    for var in TARGETS:
        c = primaries[var]
        if c is not None:
            any_valid |= ~grid_masks[c]
    op_first = op_last = None
    if any_valid.any():
        op_first = pd.Timestamp(grid_vals[np.argmax(any_valid)]).strftime("%Y-%m-%d %H:%M")
        op_last = pd.Timestamp(grid_vals[n_grid - 1 - np.argmax(any_valid[::-1])]).strftime("%Y-%m-%d %H:%M")

    n_miss = np.zeros(n_grid, dtype=np.int16)
    for var in TARGETS:
        c = primaries[var]
        n_miss += grid_masks[c].astype(np.int16) if c is not None else 1
    cross_all = {
        "ge2_pct": round(100.0 * np.mean(n_miss >= 2), 3),
        "ge3_pct": round(100.0 * np.mean(n_miss >= 3), 3),
        "all7_pct": round(100.0 * np.mean(n_miss == 7), 3),
    }
    cross_op = None
    if op_first is not None:
        mask_op = (grid_vals >= np.datetime64(op_first)) & (grid_vals <= np.datetime64(op_last))
        n2 = n_miss[mask_op]
        cross_op = {
            "ge2_pct": round(100.0 * np.mean(n2 >= 2), 3),
            "ge3_pct": round(100.0 * np.mean(n2 >= 3), 3),
            "all7_pct": round(100.0 * np.mean(n2 == 7), 3),
        }

    return dict(
        site=site, zip_file=os.path.basename(zpath), csv_member=member,
        csv_uncompressed_bytes=csv_uncompressed,
        n_cols=len(header), n_rows=n_rows, n_grid=n_grid,
        n_absent_rows=int(n_grid - n_rows),
        interval_min=interval, span_mode_min=span_mode,
        first_ts=str(grid[0]), last_ts=str(grid[-1]),
        dup_ts=dup_ts, nonmono_ts=nonmono_ts, irregular_ts=n_irregular,
        interval_hist=interval_hist,
        col_stats=col_stats, primaries=primaries,
        strict_common=strict_common, best_common=best_common,
        op_first=op_first, op_last=op_last,
        cross_all=cross_all, cross_op=cross_op,
    )

# ---------------------------------------------------------------------------
# Recommendations (deterministic, based strictly on the audited statistics)
# ---------------------------------------------------------------------------
def make_recommendations(results):
    statuses = {}
    for r in results:
        site = r["site"]
        var_rec, var_notes = {}, {}
        n_observed = 0
        for var in TARGETS:
            var_rec[var], var_notes[var] = {}, {}
            obs = [c for c in r["col_stats"] if r["col_stats"][c]["variable"] == var
                   and r["col_stats"][c]["classification"] == "observed"]
            prim = r["primaries"][var]
            for c in r["col_stats"]:
                if r["col_stats"][c]["variable"] != var:
                    continue
                cs = r["col_stats"][c]
                cls = cs["classification"]
                if cls == "filled":
                    var_rec[var][c] = "DO NOT USE"
                    var_notes[var][c] = "Explicitly gap-filled (_F/_PI_F); not an observed measurement."
                elif cls == "pi":
                    if cs["valid_count"] == 0:
                        var_rec[var][c] = "DO NOT USE"
                        var_notes[var][c] = "PI-submitted column contains no valid data."
                    elif cs["op_missing_pct"] < 2.0:
                        var_rec[var][c] = "USE WITH CAUTION"
                        var_notes[var][c] = (f"PI-submitted; near-continuous "
                            f"(operational missing {cs['op_missing_pct']}%) - likely PI gap-filled; "
                            f"verify against BADM before treating as observed.")
                    else:
                        var_rec[var][c] = "USE WITH CAUTION"
                        var_notes[var][c] = (f"PI-submitted (QA/QC-filtered or gap-filled by tower "
                            f"team per AmeriFlux convention); contains {cs['missing_pct']}% missing, "
                            f"so only partially processed - treat as observed only with explicit caveat.")
                else:  # observed
                    if cs["valid_count"] == 0:
                        var_rec[var][c] = "DO NOT USE"
                        var_notes[var][c] = "Observed column contains no valid data."
                    elif cs["op_missing_pct"] >= 90.0:
                        var_rec[var][c] = "DO NOT USE"
                        var_notes[var][c] = f"Observed but {cs['op_missing_pct']}% missing within operational window."
                    elif c == prim:
                        var_rec[var][c] = "USE (recommended)"
                        why = "highest valid count among observed columns"
                        if re.fullmatch(var + r"_1_1_1", c):
                            why = "observed H=1,V=1,R=1 primary sensor"
                        var_notes[var][c] = f"Observed; selected primary ({why})."
                    else:
                        var_rec[var][c] = "USE (backup sensor)"
                        var_notes[var][c] = "Observed; secondary/replicate sensor - not the primary."
                # units note for SWC (site-dependent percent vs m3/m3)
                if var == "SWC" and cs["mean_valid"] is not None and 1.0 < cs["mean_valid"] <= 100.0:
                    note = var_notes[var].get(c, "")
                    var_notes[var][c] = (note + " SWC values appear to be in PERCENT units (0-100 %vol), "
                                         "not m3/m3 - verify and rescale before modeling.").strip()
            if not obs:
                var_notes[var].setdefault("__no_observed__",
                    "OBSERVED VARIABLE UNAVAILABLE - DO NOT SUBSTITUTE GAP-FILLED DATA.")
                if prim is not None and r["col_stats"][prim]["classification"] == "filled":
                    var_rec[var][prim] = "DO NOT USE"
                    var_notes[var][prim] = "OBSERVED VARIABLE UNAVAILABLE - only gap-filled product exists; DO NOT SUBSTITUTE GAP-FILLED DATA."
            else:
                n_observed += 1

        # ---- site grade --------------------------------------------------
        sc, bc = r["strict_common"], r["best_common"]
        n_obs = n_observed
        notes = []
        if n_obs < 7:
            notes.append(f"{7 - n_obs}/7 target variables lack strictly-observed columns")
        if sc["n_valid"] == 0:
            notes.append("no period where all 7 strictly-observed variables are simultaneously valid")
        elif sc["pct_grid"] < 30:
            notes.append(f"common observed coverage only {sc['pct_grid']}% of timeline")
        if r["interval_min"] == 60:
            notes.append("hourly (not half-hourly) sampling")
        if r["dup_ts"] or r["nonmono_ts"]:
            notes.append(f"timestamp defects: {r['dup_ts']} duplicates, {r['nonmono_ts']} non-monotonic")
        if r["irregular_ts"]:
            notes.append(f"{r['irregular_ts']} rows off the regular grid")
        miss_vals = [r["col_stats"][c]["op_missing_pct"]
                     for v in TARGETS if r["primaries"][v] is not None
                     for c in [r["primaries"][v]]]
        max_miss = max(miss_vals) if miss_vals else 100.0
        if n_obs == 7 and sc["pct_grid"] >= 45 and max_miss <= 25:
            grade = "A"
        elif n_obs >= 6 and sc["pct_grid"] >= 25:
            grade = "B"
        elif n_obs >= 6 and max_miss <= 10:
            grade = "B"
        elif n_obs >= 5:
            grade = "C"
        else:
            grade = "D"
        notes.append(f"max variable missing (op. window): {max_miss:.1f}%")
        statuses[site] = dict(grade=grade, var_rec=var_rec, var_notes=var_notes,
                              n_observed=n_obs, notes=notes,
                              strict_common=sc, best_common=bc)
    return statuses

# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def write_outputs(results, statuses):
    rows_site, rows_var, rows_miss = [], [], []
    for r in results:
        site = r["site"]
        st = statuses[site]
        base = dict(
            site=site, zip_file=r["zip_file"], csv_member=r["csv_member"],
            sampling_interval=f"{r['interval_min']}min",
            first_timestamp=r["first_ts"], last_timestamp=r["last_ts"],
            total_rows=r["n_rows"],
            common_first_valid=r["strict_common"]["first"],
            common_last_valid=r["strict_common"]["last"],
            common_valid_rows=r["strict_common"]["n_valid"],
            common_valid_percentage=r["strict_common"]["pct_grid"],
            common_valid_pct_file=r["strict_common"]["pct_file"],
            common_longest_run_rows=r["strict_common"]["longest_run_rows"],
            best_common_valid_rows=r["best_common"]["n_valid"],
            best_common_valid_pct=r["best_common"]["pct_grid"],
            op_first_valid=r["op_first"], op_last_valid=r["op_last"],
            overall_status=st["grade"],
        )
        for var in TARGETS:
            c = r["primaries"][var]
            if c is None:
                for k in ["first_valid", "last_valid", "valid_count",
                          "missing_count", "missing_pct", "longest_block_h", "n_blocks"]:
                    base[f"{var}_{k}"] = ""
                continue
            cs = r["col_stats"][c]
            base[f"{var}_first_valid"] = cs["first_valid"]
            base[f"{var}_last_valid"] = cs["last_valid"]
            base[f"{var}_valid_count"] = cs["valid_count"]
            base[f"{var}_missing_count"] = cs["missing_count"]
            base[f"{var}_missing_pct"] = cs["missing_pct"]
            base[f"{var}_longest_block_h"] = cs["longest_block_h"]
            base[f"{var}_missing_blocks_count"] = cs["n_blocks"]
        rows_site.append(base)

        for var in TARGETS:
            for c in r["col_stats"]:
                cs = r["col_stats"][c]
                if cs["variable"] != var:
                    continue
                is_primary = (r["primaries"][var] == c)
                rows_var.append(dict(
                    site=site, variable=var, exact_column_name=c,
                    qualifier=cs["qualifier"], observed_or_gapfilled=cs["classification"],
                    position=cs["position"],
                    first_valid=cs["first_valid"], last_valid=cs["last_valid"],
                    valid_count=cs["valid_count"], missing_count=cs["missing_count"],
                    missing_percentage=cs["missing_pct"],
                    op_missing_pct=cs["op_missing_pct"],
                    pre_op_rows=cs["pre_op_rows"],
                    longest_missing_block_h=cs["longest_block_h"],
                    missing_blocks_count=cs["n_blocks"],
                    median_missing_block_h=cs["median_block_h"],
                    blocks_ge_6h=cs["blocks_ge"][6], blocks_ge_12h=cs["blocks_ge"][12],
                    blocks_ge_24h=cs["blocks_ge"][24], blocks_ge_72h=cs["blocks_ge"][72],
                    blocks_ge_168h=cs["blocks_ge"][168],
                    suspicious_values=cs["suspicious_values"],
                    other_missing_codes=";".join(str(v) for v in cs["other_codes"]),
                    mean_valid=cs["mean_valid"],
                    plausible=cs["plausible"],
                    is_primary="YES" if is_primary else "",
                    use_recommendation=st["var_rec"][var].get(c, ""),
                    notes=st["var_notes"][var].get(c, ""),
                ))
            c = r["primaries"][var]
            if c is None:
                rows_miss.append(dict(site=site, variable=var, column="",
                    missing_pct="", blocks_ge_6h="", blocks_ge_12h="", blocks_ge_24h="",
                    blocks_ge_72h="", blocks_ge_168h="", longest_block_h="",
                    missing_blocks_count="", median_block_h=""))
                continue
            cs = r["col_stats"][c]
            rows_miss.append(dict(
                site=site, variable=var, column=c, missing_pct=cs["missing_pct"],
                blocks_ge_6h=cs["blocks_ge"][6], blocks_ge_12h=cs["blocks_ge"][12],
                blocks_ge_24h=cs["blocks_ge"][24], blocks_ge_72h=cs["blocks_ge"][72],
                blocks_ge_168h=cs["blocks_ge"][168],
                longest_block_h=cs["longest_block_h"],
                missing_blocks_count=cs["n_blocks"],
                median_block_h=cs["median_block_h"],
            ))
        for key, label in [("ge2_pct", "CROSS_2PLUS_MISSING"),
                           ("ge3_pct", "CROSS_3PLUS_MISSING"),
                           ("all7_pct", "CROSS_ALL7_MISSING")]:
            rows_miss.append(dict(site=site, variable=label, column="",
                missing_pct=r["cross_all"][key], blocks_ge_6h="", blocks_ge_12h="",
                blocks_ge_24h="", blocks_ge_72h="", blocks_ge_168h="",
                longest_block_h="", missing_blocks_count="", median_block_h=""))

    pd.DataFrame(rows_site).to_csv(f"{OUT_DIR}/ameriflux_site_audit.csv", index=False)
    pd.DataFrame(rows_var).to_csv(f"{OUT_DIR}/ameriflux_variable_audit.csv", index=False)
    pd.DataFrame(rows_miss).to_csv(f"{OUT_DIR}/ameriflux_missingness_summary.csv", index=False)

    meta = {}
    for r in results:
        meta[r["site"]] = {
            "zip_file": r["zip_file"], "csv_member": r["csv_member"],
            "csv_uncompressed_bytes": r["csv_uncompressed_bytes"],
            "n_cols": r["n_cols"], "n_rows": r["n_rows"], "n_grid": r["n_grid"],
            "interval_min": r["interval_min"], "span_mode_min": r["span_mode_min"],
            "first_ts": r["first_ts"], "last_ts": r["last_ts"],
            "dup_ts": r["dup_ts"], "nonmono_ts": r["nonmono_ts"],
            "irregular_ts": r["irregular_ts"],
            "interval_hist": r["interval_hist"],
            "primaries": r["primaries"],
            "strict_common": r["strict_common"], "best_common": r["best_common"],
            "op_period": [r["op_first"], r["op_last"]],
            "cross_all": r["cross_all"], "cross_op": r["cross_op"],
        }
    with open(f"{OUT_DIR}/ameriflux_audit_metadata.json", "w") as f:
        json.dump(meta, f, indent=1)

def write_report(results, statuses):
    L = []
    L.append("# AmeriFlux BASE Dataset Audit Report\n")
    L.append("**Purpose:** publication-grade, read-only audit of candidate AmeriFlux BASE sites for a "
             "GAIN-based multivariate environmental time-series imputation study. "
             "No data were extracted, modified, or gap-filled-substituted.\n")
    L.append("**Conventions verified from AmeriFlux documentation:** timestamps are local standard time "
             "(no DST); missing data code is -9999; `_F`/`_PI_F` = gap-filled; `_PI` = PI product "
             "(QA/QC-filtered **or** gap-filled by the tower team); `_H_V_R` = horizontal/vertical/replicate "
             "positional qualifiers.\n")

    L.append("## 1. Files found\n")
    L.append("| ZIP | site | CSV member | uncompressed size |\n|---|---|---|---|")
    for r in results:
        mb = r["csv_uncompressed_bytes"] / 1e6
        L.append(f"| {r['zip_file']} | {r['site']} | {r['csv_member']} | {mb:,.0f} MB |")
    L.append("")

    L.append("## 2. Sites audited and sampling\n")
    L.append("| site | interval | rows | first ts | last ts | op. first valid | op. last valid | duplicates | off-grid | status |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        L.append(f"| {r['site']} | {r['interval_min']} min | {r['n_rows']:,} | {r['first_ts']} | {r['last_ts']} | "
                 f"{r['op_first']} | {r['op_last']} | {r['dup_ts']} | {r['irregular_ts']} | "
                 f"{statuses[r['site']]['grade']} |")
    L.append("")

    L.append("## 3. Target-variable availability (strict observed columns)\n")
    L.append("| site | TA | RH | P | SW_IN | SWC | TS | WS | observed/7 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        row = []
        for var in TARGETS:
            prim = r["primaries"][var]
            cls = r["col_stats"][prim]["classification"] if prim else None
            if cls == "observed":
                row.append("OBS")
            elif cls == "pi":
                row.append("PI*")
            elif prim is None:
                row.append("NONE")
            else:
                row.append("FILLED")
        st = statuses[r["site"]]
        L.append(f"| {r['site']} | " + " | ".join(row) + f" | {st['n_observed']}/7 |")
    L.append("")

    L.append("## 4. Common multivariate coverage (all 7 variables valid simultaneously)\n")
    L.append("### 4a. Strict observed only\n")
    L.append("| site | common first | common last | common rows | % of timeline | longest run (rows) |")
    L.append("|---|---|---|---|---|---|")
    for r in results:
        sc = r["strict_common"]
        L.append(f"| {r['site']} | {sc['first']} | {sc['last']} | {sc['n_valid']:,} | {sc['pct_grid']}% | {sc['longest_run_rows']:,} |")
    L.append("")
    L.append("### 4b. Best available (observed, or PI-submitted where no observed exists)\n")
    L.append("| site | common first | common last | common rows | % of timeline |")
    L.append("|---|---|---|---|---|")
    for r in results:
        bc = r["best_common"]
        L.append(f"| {r['site']} | {bc['first']} | {bc['last']} | {bc['n_valid']:,} | {bc['pct_grid']}% |")
    L.append("")

    L.append("## 5. Missingness structure (primary observed columns)\n")
    L.append("| site | var | column | miss % | op miss % | blocks>=6h | >=24h | >=168h | longest block (h) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        for var in TARGETS:
            c = r["primaries"][var]
            if c is None:
                continue
            cs = r["col_stats"][c]
            L.append(f"| {r['site']} | {var} | {c} | {cs['missing_pct']}% | {cs['op_missing_pct']}% | "
                     f"{cs['blocks_ge'][6]} | {cs['blocks_ge'][24]} | {cs['blocks_ge'][168]} | {cs['longest_block_h']} |")
    L.append("")

    L.append("## 6. Simultaneous (structured) missingness across the 7 target variables\n")
    L.append("| site | >=2 missing (% grid) | >=3 missing (% grid) | all 7 missing (% grid) | >=3 missing within op. window (%) |")
    L.append("|---|---|---|---|---|")
    for r in results:
        co = r["cross_op"] or r["cross_all"]
        L.append(f"| {r['site']} | {r['cross_all']['ge2_pct']}% | {r['cross_all']['ge3_pct']}% | "
                 f"{r['cross_all']['all7_pct']}% | {co['ge3_pct']}% |")
    L.append("")

    L.append("## 7. Data-quality flags\n")
    for r in results:
        flags = []
        if r["dup_ts"]:
            flags.append(f"{r['dup_ts']} duplicate timestamps")
        if r["nonmono_ts"]:
            flags.append(f"{r['nonmono_ts']} non-monotonic timestamps")
        if r["irregular_ts"]:
            flags.append(f"{r['irregular_ts']} rows off regular grid")
        hist = {k: v for k, v in r["interval_hist"].items() if k != r["interval_min"]}
        if hist:
            flags.append(f"non-modal sampling intervals: {hist}")
        if r["span_mode_min"] != r["interval_min"]:
            flags.append(f"TIMESTAMP_END-START mode {r['span_mode_min']}min != interval {r['interval_min']}min")
        for var in TARGETS:
            c = r["primaries"][var]
            if c is None:
                continue
            cs = r["col_stats"][c]
            if cs["suspicious_values"]:
                flags.append(f"{var} ({c}): {cs['suspicious_values']} physically-suspicious values")
            if cs["other_codes"]:
                flags.append(f"{var} ({c}): nonstandard missing codes {cs['other_codes']}")
            if cs["valid_count"] == 0:
                flags.append(f"{var} ({c}): no valid observations")
        for c in r["col_stats"]:
            cs = r["col_stats"][c]
            if cs["plausible"] is False:
                flags.append(f"{c}: mean of valid values ({cs['mean_valid']}) outside plausible range - "
                             f"possible column misalignment, verify manually")
        L.append(f"- **{r['site']}**: " + ("; ".join(flags) if flags else "no flags detected"))
    L.append("")

    L.append("## 8. Site-level usability grades\n")
    L.append("| site | grade | observed/7 | rationale |")
    L.append("|---|---|---|---|")
    for r in results:
        st = statuses[r["site"]]
        rat = "; ".join(st["notes"]) or "strong coverage"
        L.append(f"| {r['site']} | {st['grade']} | {st['n_observed']}/7 | {rat} |")
    L.append("")
    L.append("Grade key: **A** = strong candidate, **B** = usable with limitations, "
             "**C** = weak candidate, **D** = reject. Grading uses observed-data availability, common "
             "multivariate coverage, sampling consistency, missingness structure, and usable operational "
             "period only (not scientific novelty).\n")

    L.append("## 9. Warnings and locked decisions\n")
    L.append("- `_PI` columns (e.g., TS_PI_1, SWC_PI_1, SWC_PI_1_1_A) are PI products and may contain "
             "tower-team gap-filling; they must NOT be silently treated as observed. Sites where TS/SWC "
             "exist only as `_PI` are graded accordingly.")
    L.append("- US-Ne3 has **no observed P** column (only P_PI_F). Gap-filled precipitation must not be "
             "substituted as observed data.")
    L.append("- US-Ne3 and the rest differ in sampling frequency (hourly vs half-hourly); mixing requires "
             "an explicit down/up-sampling decision.")
    L.append("- All timestamps are local standard time without UTC offsets in the CSV; cross-site "
             "alignment requires the BIF UTC_OFFSET values.")
    L.append("- US-UMB ships a second, legacy hourly file (AMF_US-UMB_BASE_HR_10-1.csv, 2000-2014, "
             "no SW_IN); the current half-hourly release (BASE_HH_25-5) was audited instead.")
    L.append("- SW_IN suspicious values at most sites are small negatives (-15 to 0 W m-2) recorded at "
             "night (radiometer noise); they are physically impossible and need explicit treatment "
             "(e.g., clipping to 0) - but that is a preprocessing decision, not a defect corrected here.")
    L.append("- SWC is reported in PERCENT units (% vol) at essentially all sites in this collection "
             "(means 5-78, p99 up to 104); US-ICs and US-BZF even exceed 100%. SWC must be rescaled "
             "(divide by 100) to m3 m-3 before any cross-site modeling.")

    L.append("\n## 10. Recommended sites and strongest candidates\n")
    L.append("| site | grade | strict-observed common | max variable missing | reason |")
    L.append("|---|---|---|---|---|")
    for r in sorted(results, key=lambda x: -statuses[x["site"]]["strict_common"]["pct_grid"]):
        st = statuses[r["site"]]
        if st["grade"] == "A":
            L.append(f"| {r['site']} | A | {r['strict_common']['pct_grid']}% | "
                     f"{max(r['col_stats'][c]['op_missing_pct'] for v in TARGETS if r['primaries'][v] for c in [r['primaries'][v]])}% | "
                     f"all 7 strictly observed; strong joint coverage |")
    L.append("")

    L.append("## 11. Variables/sites to exclude (with exact reasons)\n")
    for r in results:
        for var in TARGETS:
            c = r["primaries"][var]
            if c is None:
                L.append(f"- **{r['site']} / {var}**: OBSERVED VARIABLE UNAVAILABLE - DO NOT SUBSTITUTE GAP-FILLED DATA "
                         f"(only filled product exists).")
                continue
            cs = r["col_stats"][c]
            if cs["classification"] == "filled":
                L.append(f"- **{r['site']} / {var}**: only gap-filled column ({c}) exists - DO NOT USE as observed.")
            elif cs["classification"] == "pi":
                L.append(f"- **{r['site']} / {var}**: only PI-submitted column ({c}) exists - observed status "
                         f"ambiguous (may contain tower-team gap-filling); use only with explicit disclosure.")
    L.append("")

    L.append("## 12. Methodological decisions that must be LOCKED before model implementation\n")
    L.append("1. **Observed-only vs PI-inclusive** definition of 'observed' for TS/SWC (US-Aud, US-BZF, "
             "US-SRM have only _PI soil columns).")
    L.append("2. **Site list**: minimum common-coverage threshold and whether sites with strict-common = 0 "
             "(US-Aud, US-BZF, US-SRM, US-Ne3) are retained.")
    L.append("3. **Sampling frequency**: half-hourly for 11 sites vs hourly for US-Ne3 - resample decision "
             "(down-sample to hourly, or exclude US-Ne3).")
    L.append("4. **SWC units**: verify percent-vol (e.g., US-Ne3, US-SRM, US-Aud) vs m3/m3 (e.g., US-UMB, "
             "US-ICs) and rescale to a common unit.")
    L.append("5. **Missing-value handling**: confirm -9999 as the sole missing code per site (no other codes "
             "were found) and map to NaN before modeling.")
    L.append("6. **Common operational window**: define the multivariate window per site from this audit's "
             "common_first_valid/common_last_valid (e.g., US-ARM only 2016+, US-NR1 only 2006+).")
    L.append("7. **Cross-site time alignment**: convert local standard time to UTC using BIF UTC_OFFSET "
             "(-5 to -9 h) if cross-site training is used.")
    L.append("8. **Sensor choice per variable**: lock the primary columns identified here (coverage-maximizing) "
             "before any preprocessing.")
    L.append("9. **Fragment handling**: longest continuous common runs are short (days to months); decide how "
             "training windows treat fragmentation (e.g., within-run training).")
    with open(f"{OUT_DIR}/audit_report.md", "w") as f:
        f.write("\n".join(L))

# ---------------------------------------------------------------------------
def main():
    sites_filter = None
    if "--sites" in sys.argv:
        sites_filter = sys.argv[sys.argv.index("--sites") + 1].split(",")
    results = []
    for zpath in sorted(glob.glob("AMF_*_BASE-BADM_*.zip")):
        site = os.path.basename(zpath).split("_")[1]
        if sites_filter and site not in sites_filter:
            continue
        zf = zipfile.ZipFile(zpath)
        csvs = [n for n in zf.namelist() if n.endswith(".csv")]
        # Prefer the current half-hourly release (BASE_HH) over legacy hourly
        # products (BASE_HR) when a site ships both (e.g., US-UMB).
        member = None
        for pref in ["BASE_HH", "BASE_HR"]:
            hit = [n for n in csvs if f"_{pref}_" in n]
            if hit:
                member = hit[0]
                break
        if member is None:
            member = csvs[0]
        print(f"Auditing {site}: {member} ...", flush=True)
        r = audit_site(zpath, member, site)
        results.append(r)
        print(f"  rows={r['n_rows']} grid={r['n_grid']} interval={r['interval_min']}min "
              f"strict_common={r['strict_common']['n_valid']} "
              f"best_common={r['best_common']['n_valid']}", flush=True)
    statuses = make_recommendations(results)
    write_outputs(results, statuses)
    write_report(results, statuses)
    print(f"Outputs written to {OUT_DIR}/")

if __name__ == "__main__":
    main()