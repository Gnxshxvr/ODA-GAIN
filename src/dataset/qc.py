"""
Locked Quality Control (QC) rules per dataset_lock_specification.md Section 5.
Applies transformations and returns clean data along with transformation counts.
"""
from typing import Dict, Tuple
import numpy as np
import pandas as pd

MISSING_THRESHOLD = -1000.0


def apply_qc(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Applies the audit's locked QC rules:
    1. Values <= -1000.0 -> NaN (AmeriFlux missing code -9999 and anomalies)
    2. SWC: Raw > 100% -> NaN, Raw < 0% -> NaN, divide valid percent by 100 -> m3/m3
    3. SW_IN: [-50, 0) W/m2 -> 0.0 (night radiometer noise), < -50 -> NaN
    4. RH: Clip > 100 to 100.0, < 0 -> NaN
    5. WS: < 0 -> NaN
    6. TA, TS: Values <= -1000 already NaN; within valid bounds.
    """
    df = df.copy()
    qc_stats = {}

    # Step 1: General missing code threshold <= -1000
    for v in ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]:
        if v in df.columns:
            mask_bad = df[v] <= MISSING_THRESHOLD
            count_bad = int(mask_bad.sum())
            if count_bad > 0:
                df.loc[mask_bad, v] = np.nan
            qc_stats[f"{v}_missing_code_count"] = count_bad

    # Step 2: SWC unit conversion & bounds
    if "SWC" in df.columns:
        swc = df["SWC"].values.copy()
        unphysical_high = (swc > 100.0)
        unphysical_low = (swc < 0.0)
        qc_stats["SWC_gt_100_count"] = int(np.nansum(unphysical_high))
        qc_stats["SWC_lt_0_count"] = int(np.nansum(unphysical_low))
        
        swc[unphysical_high] = np.nan
        swc[unphysical_low] = np.nan
        # Divide percent volume by 100
        swc = swc / 100.0
        df["SWC"] = swc

    # Step 3: SW_IN night noise clip & invalid threshold
    if "SW_IN" in df.columns:
        sw = df["SW_IN"].values.copy()
        night_noise = (sw >= -50.0) & (sw < 0.0)
        invalid_sw = (sw < -50.0)
        qc_stats["SW_IN_clipped_to_zero_count"] = int(np.nansum(night_noise))
        qc_stats["SW_IN_lt_minus_50_count"] = int(np.nansum(invalid_sw))
        
        sw[night_noise] = 0.0
        sw[invalid_sw] = np.nan
        df["SW_IN"] = sw

    # Step 4: RH clip to [0, 100]
    if "RH" in df.columns:
        rh = df["RH"].values.copy()
        high_rh = (rh > 100.0)
        low_rh = (rh < 0.0)
        qc_stats["RH_clipped_to_100_count"] = int(np.nansum(high_rh))
        qc_stats["RH_lt_0_count"] = int(np.nansum(low_rh))
        
        rh[high_rh] = 100.0
        rh[low_rh] = np.nan
        df["RH"] = rh

    # Step 5: WS >= 0
    if "WS" in df.columns:
        ws = df["WS"].values.copy()
        neg_ws = (ws < 0.0)
        qc_stats["WS_lt_0_count"] = int(np.nansum(neg_ws))
        ws[neg_ws] = np.nan
        df["WS"] = ws

    return df, qc_stats
