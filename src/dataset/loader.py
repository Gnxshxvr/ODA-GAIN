"""
Streaming loader for AmeriFlux BASE-BADM ZIP files.
Enforces site tiers, locked primary columns, and strictly rejects excluded sites.
"""
import glob
import io
import json
import os
import zipfile
import numpy as np
import pandas as pd

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]

# Locked configuration
TIER_1_SITES = ["CA-LP1", "US-Me6", "US-UMB"]
TIER_2_SITES = ["US-ARM", "US-GLE"]
ROBUSTNESS_SITES = ["US-NR1", "US-ICs"]
LOCKED_SITES = TIER_1_SITES + TIER_2_SITES + ROBUSTNESS_SITES

EXCLUDED_SITES = ["US-Ne3", "US-Aud", "US-BZF", "US-SRM", "US-Ho1"]

LOCKED_COLUMNS = {
    "CA-LP1": {
        "TA": "TA", "RH": "RH", "P": "P", "SW_IN": "SW_IN",
        "SWC": "SWC_1_1_1", "TS": "TS_1_3_1", "WS": "WS"
    },
    "US-Me6": {
        "TA": "TA_1_1_2", "RH": "RH", "P": "P", "SW_IN": "SW_IN",
        "SWC": "SWC_4_1_1", "TS": "TS_1_2_1", "WS": "WS"
    },
    "US-UMB": {
        "TA": "TA", "RH": "RH", "P": "P", "SW_IN": "SW_IN",
        "SWC": "SWC_1_1_1", "TS": "TS_1_1_1", "WS": "WS"
    },
    "US-ARM": {
        "TA": "TA_1_1_1", "RH": "RH_1_1_1", "P": "P_1_1_1", "SW_IN": "SW_IN_1_1_1",
        "SWC": "SWC_3_3_1", "TS": "TS_3_3_1", "WS": "WS_1_1_1"
    },
    "US-GLE": {
        "TA": "TA_1_1_1", "RH": "RH_1_1_1", "P": "P", "SW_IN": "SW_IN_1_1_1",
        "SWC": "SWC_1_4_1", "TS": "TS_1_6_1", "WS": "WS_1_1_1"
    },
    "US-NR1": {
        "TA": "TA_1_1_1", "RH": "RH_1_2_1", "P": "P_1_1_1", "SW_IN": "SW_IN_1_1_1",
        "SWC": "SWC_1_1_1", "TS": "TS_1_1_1", "WS": "WS_1_1_1"
    },
    "US-ICs": {
        "TA": "TA", "RH": "RH", "P": "P", "SW_IN": "SW_IN",
        "SWC": "SWC_2_1_1", "TS": "TS_1_1_1", "WS": "WS"
    },
}


def find_zip_and_member(site: str, data_dir: str = "."):
    if site in EXCLUDED_SITES:
        raise ValueError(
            f"Site '{site}' is EXCLUDED from the strict-observed experiment per locked specification."
        )
    if site not in LOCKED_SITES:
        raise ValueError(f"Site '{site}' is not in the approved locked sites list: {LOCKED_SITES}")

    # Locate zip file
    pattern = os.path.join(data_dir, f"AMF_{site}_BASE-BADM_*.zip")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"Could not find ZIP file for site '{site}' in '{data_dir}' (pattern: {pattern})")
    zpath = matches[0]

    # Inspect CSV members inside ZIP
    with zipfile.ZipFile(zpath) as zf:
        csvs = [n for n in zf.namelist() if n.endswith(".csv")]
        member = None
        for pref in ["BASE_HH", "BASE_HR"]:
            hit = [n for n in csvs if f"_{pref}_" in n]
            if hit:
                member = hit[0]
                break
        if member is None and csvs:
            member = csvs[0]
        if member is None:
            raise FileNotFoundError(f"No CSV member found in ZIP file: {zpath}")

    return zpath, member


def load_raw_site_dataframe(site: str, data_dir: str = ".") -> pd.DataFrame:
    """
    Streams the exact locked columns + TIMESTAMP_START from the site's ZIP archive.
    Does not extract the ZIP file to disk.
    """
    zpath, member = find_zip_and_member(site, data_dir)
    col_mapping = LOCKED_COLUMNS[site]
    csv_cols = ["TIMESTAMP_START"] + [col_mapping[v] for v in TARGET_VARIABLES]

    with zipfile.ZipFile(zpath) as zf:
        # Pass 1: read header and count comments
        with io.TextIOWrapper(zf.open(member), encoding="utf-8", errors="replace") as stream:
            header = None
            n_comment = 0
            for line in stream:
                if line.startswith("#"):
                    n_comment += 1
                else:
                    header = line.strip().split(",")
                    break
            if header is None:
                raise ValueError(f"No CSV header found in {member}")

        # Check all required columns exist
        missing_cols = [c for c in csv_cols if c not in header]
        if missing_cols:
            raise KeyError(f"Missing locked columns in {member}: {missing_cols}")

        # Pass 2: stream CSV chunked or full using usecols
        with io.TextIOWrapper(zf.open(member), encoding="utf-8", errors="replace") as stream:
            df = pd.read_csv(
                stream,
                skiprows=n_comment,
                usecols=csv_cols,
                na_values=[-9999, "-9999"],
                dtype={c: "float64" for c in csv_cols if c != "TIMESTAMP_START"},
            )

    # Rename columns to standard variable names: TA, RH, P, SW_IN, SWC, TS, WS
    rename_dict = {col_mapping[v]: v for v in TARGET_VARIABLES}
    df = df.rename(columns=rename_dict)

    # Parse timestamps
    df["TIMESTAMP_START"] = pd.to_datetime(df["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M")
    return df
