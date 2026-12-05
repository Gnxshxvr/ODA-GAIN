"""
Self-test suite for MDS (Marginal Distribution Sampling) baseline.
Verifies all 10 mandatory reliability and anti-leakage requirements from Section 14.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from src.baselines.mds import MET_INDICES, TARGET_VARIABLES, impute_mds


def test_mds_self_checks():
    # 10 days of half-hourly data (480 steps), 7 variables
    T = 480
    V = 7
    base_time = pd.Timestamp("2020-01-01 00:00:00")
    timestamps = np.array([base_time + pd.Timedelta(minutes=30 * t) for t in range(T)])

    # Initialize synthetic physical values
    # TA (0): 20.0, RH (1): 60.0, P (2): 0.0, SW_IN (3): 400.0, SWC (4): 0.25, TS (5): 15.0, WS (6): 3.0
    values = np.zeros((1, T, V), dtype=np.float32)
    values[0, :, 0] = 20.0   # TA
    values[0, :, 1] = 60.0   # RH
    values[0, :, 2] = 0.0    # P
    values[0, :, 3] = 400.0  # SW_IN
    values[0, :, 4] = 0.25   # SWC
    values[0, :, 5] = 15.0   # TS
    values[0, :, 6] = 3.0    # WS

    # Fully observed mask initially
    mask = np.ones((1, T, V), dtype=np.float32)

    # Set target variable for test: SWC (col 4)
    # Give candidate point at t=10 a specific SWC value of 0.35
    values[0, 10, 4] = 0.35

    # Check 1: A known observed value is preserved (hard imputation)
    # Check on fully observed data
    imputed, stats = impute_mds(values, mask, timestamps)
    assert np.allclose(imputed, values), "Check 1 FAIL: Observed values must be preserved bitwise."
    print("Check 1 PASS: Observed values preserved.")

    # Check 2: An artificially masked target does not appear in its own candidate pool
    # Mask target SWC at t=100 with a distinctive ground truth value 999.0
    values[0, 100, 4] = 999.0
    mask[0, 100, 4] = 0.0  # Masked!
    # Set all other SWC values to 0.50
    values[0, :, 4] = 0.50
    values[0, 100, 4] = 999.0  # target ground truth
    imputed, stats = impute_mds(values, mask, timestamps)
    assert imputed[0, 100, 4] != 999.0, "Check 2 FAIL: Target ground-truth leaked into candidate pool!"
    assert np.isclose(imputed[0, 100, 4], 0.50), "Check 2 FAIL: Expected candidate mean 0.50."
    print("Check 2 PASS: Artificially masked target does not leak into candidate pool.")

    # Check 3: A candidate outside the meteorological tolerance is rejected
    # At t=100, TA=20.0, RH=60.0, SW_IN=400.0.
    # Set all candidates' SW_IN to 500.0 (diff = 100 > tol 50), TA to 30.0 (diff = 10 > tol 2.5)
    # and give them SWC = 0.88.
    # Ensure candidates at other hours don't match MDV by setting their hours different
    values_mismatch = values.copy()
    mask_mismatch = mask.copy()
    values_mismatch[0, :, 3] = 600.0  # Outside SW_IN tol
    values_mismatch[0, 100, 3] = 400.0
    values_mismatch[0, :, 0] = 30.0   # Outside TA tol
    values_mismatch[0, 100, 0] = 20.0
    # Also mask candidates at the exact same hour across days so Tier 3/MDV doesn't match
    # Or test explicitly with min_candidates=1 and tolerance
    # Let's test a candidate at t=90 (different hour) with out-of-tolerance met
    values_test3 = values.copy()
    mask_test3 = np.zeros((1, T, V), dtype=np.float32)
    # Only observed at t=100 (except SWC) and t=50 (candidate)
    mask_test3[0, 100, :] = 1.0
    mask_test3[0, 100, 4] = 0.0  # SWC missing at t=100
    mask_test3[0, 50, :] = 1.0   # candidate observed at t=50
    values_test3[0, 50, 4] = 0.77  # candidate SWC
    # Set candidate t=50 SW_IN to 600 (eval t=100 is 400 -> diff 200 > 50)
    values_test3[0, 50, 3] = 600.0
    values_test3[0, 100, 3] = 400.0
    # Candidate hour different from t=100:
    # 50 % 48 != 100 % 48 (50 % 48 = 2, 100 % 48 = 4 -> 1 hour diff = 1.0 hour, let's make it 3 hours diff)
    # t=40: 40 % 48 = 40, 100 % 48 = 4 (diff = 12 hours)
    mask_test3[0, 50, :] = 0.0
    mask_test3[0, 40, :] = 1.0
    values_test3[0, 40, 4] = 0.77
    values_test3[0, 40, 3] = 600.0
    values_test3[0, 100, 3] = 400.0
    imputed3, stats3 = impute_mds(values_test3, mask_test3, timestamps)
    assert np.isnan(imputed3[0, 100, 4]), "Check 3 FAIL: Candidate outside tolerance must be rejected."
    print("Check 3 PASS: Candidate outside tolerance rejected.")

    # Check 4: A candidate inside tolerance is accepted
    # Set candidate t=40 SW_IN to 420 (diff = 20 <= 50), TA to 21.0 (diff 1.0 <= 2.5), RH to 62.0 (diff 2.0 <= 5.0)
    values_test3[0, 40, 3] = 420.0
    values_test3[0, 40, 0] = 21.0
    values_test3[0, 40, 1] = 62.0
    imputed4, stats4 = impute_mds(values_test3, mask_test3, timestamps)
    assert np.isclose(imputed4[0, 100, 4], 0.77), f"Check 4 FAIL: Inside tolerance candidate should be accepted, got {imputed4[0, 100, 4]}"
    assert stats4["tier_counts"]["tier_1_strict_met_7d"] == 1
    print("Check 4 PASS: Candidate inside tolerance accepted via Tier 1.")

    # Check 5: ±7-day search works
    # Candidate at 5 days away (5 * 48 = 240 steps away)
    t_cand = 100 + 240  # 340 < 480
    mask_test5 = np.zeros((1, T, V), dtype=np.float32)
    mask_test5[0, 100, :] = 1.0
    mask_test5[0, 100, 4] = 0.0  # target missing
    mask_test5[0, t_cand, :] = 1.0  # candidate 5 days away
    values_test5 = values.copy()
    values_test5[0, t_cand, 4] = 0.42
    imputed5, stats5 = impute_mds(values_test5, mask_test5, timestamps)
    assert np.isclose(imputed5[0, 100, 4], 0.42), "Check 5 FAIL: 5-day candidate within ±7d must be accepted."
    print("Check 5 PASS: ±7-day search works.")

    # Check 6: ±14-day fallback works
    # Candidate at 10 days away (10 * 48 = 480, let's create a 700-step array)
    T_long = 720
    ts_long = np.array([base_time + pd.Timedelta(minutes=30 * t) for t in range(T_long)])
    val_long = np.full((1, T_long, V), 20.0, dtype=np.float32)
    val_long[0, :, 3] = 400.0
    val_long[0, :, 1] = 60.0
    mask_long = np.zeros((1, T_long, V), dtype=np.float32)
    mask_long[0, 100, :] = 1.0
    mask_long[0, 100, 4] = 0.0  # missing at t=100
    # Place candidate at 10 days away (10 * 48 = 480 steps away -> t=580)
    # > 7 days (336 steps), <= 14 days (672 steps)
    t_10d = 100 + 480
    mask_long[0, t_10d, :] = 1.0
    val_long[0, t_10d, 4] = 0.63
    imputed6, stats6 = impute_mds(val_long, mask_long, ts_long)
    assert np.isclose(imputed6[0, 100, 4], 0.63), f"Check 6 FAIL: 10-day candidate should be accepted in wide window, got {imputed6[0, 100, 4]}"
    assert stats6["tier_counts"]["tier_4_strict_met_14d"] == 1
    print("Check 6 PASS: ±14-day fallback works (Tier 4).")

    # Check 7: An unresolved target returns NaN rather than a fabricated value
    # Variable 4 has zero valid observations anywhere in the series
    mask_unresolved = np.ones((1, T_long, V), dtype=np.float32)
    mask_unresolved[0, :, 4] = 0.0  # variable 4 missing everywhere
    imputed7, stats7 = impute_mds(val_long, mask_unresolved, ts_long)
    assert np.isnan(imputed7[0, 100, 4]), "Check 7 FAIL: Unresolved target must be NaN."
    assert stats7["unresolved"] == T_long, f"Check 7 FAIL: Expected {T_long} unresolved, got {stats7['unresolved']}"
    print("Check 7 PASS: Unresolved target returns NaN.")

    # Check 8: Physical-unit comparisons are being used
    # If values were standardized (mean=0, std=1), tolerance ±50 W/m² would cover 50 standard deviations!
    # In physical space, a radiation diff of 60 W/m² exceeds 50.0 and must be rejected.
    val_phys = values_test3.copy()
    val_phys[0, 40, 3] = 460.0  # diff = 60 > 50
    val_phys[0, 100, 3] = 400.0
    imputed8, _ = impute_mds(val_phys, mask_test3, timestamps)
    assert np.isnan(imputed8[0, 100, 4]), "Check 8 FAIL: 60 W/m² difference must exceed 50 W/m² physical tolerance."
    print("Check 8 PASS: Physical units tolerance correctly enforced.")

    # Check 9: Output shape matches existing evaluator
    assert imputed.shape == values.shape, f"Check 9 FAIL: Shape mismatch {imputed.shape} vs {values.shape}"
    assert imputed.dtype == np.float32, f"Check 9 FAIL: Dtype {imputed.dtype} != float32"
    print("Check 9 PASS: Output shape and dtype match.")

    # Check 10: No NaN/Inf is silently converted into a valid prediction
    val_nan = values.copy()
    val_nan[0, 10, 4] = np.nan
    mask_nan = mask.copy()
    mask_nan[0, 10, 4] = 1.0  # erroneously marked observed despite NaN
    # Impute missing cell at t=100
    mask_nan[0, 100, 4] = 0.0
    # All other points have no observation
    mask_nan[0, :, 4] = 0.0
    mask_nan[0, 10, 4] = 1.0  # only candidate is NaN
    imputed10, stats10 = impute_mds(val_nan, mask_nan, timestamps)
    assert np.isnan(imputed10[0, 100, 4]), "Check 10 FAIL: NaN candidate must not create valid prediction."
    print("Check 10 PASS: No NaN/Inf silently converted.")

    print("\n==========================================")
    print("ALL 10 MDS RELIABILITY & ANTI-LEAKAGE SELF-TESTS PASSED!")
    print("==========================================")


if __name__ == "__main__":
    test_mds_self_checks()
