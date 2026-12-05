"""
Statistical Significance Engine per Phase 11 of ODA-GAIN Scientific & Reproducibility Repair.
- Non-parametric paired bootstrap test (10,000 resamples)
- Paired Wilcoxon signed-rank test
- Holm-Bonferroni step-down correction for multiple testing
- Cohen's d effect size and 95% bootstrap confidence intervals
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats


def paired_bootstrap_test(
    diffs: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Tuple[float, Tuple[float, float], float]:
    """
    Computes two-sided paired bootstrap p-value and 95% confidence interval
    for the mean difference (e_baseline - e_candidate).
    Positive diffs mean baseline has higher error (candidate is better).

    Returns:
        p_val: two-sided bootstrap p-value
        (ci_low, ci_high): 95% percentile confidence interval
        mean_diff: sample mean difference
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return np.nan, (np.nan, np.nan), np.nan

    mean_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    boot_indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diffs[boot_indices], axis=1)

    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    # Two-sided empirical p-value centered at 0 under null hypothesis
    # H0: mean_diff == 0
    centered_means = boot_means - mean_diff
    p_val = float(np.mean(np.abs(centered_means) >= np.abs(mean_diff)))

    return p_val, (ci_low, ci_high), mean_diff


def hierarchical_site_bootstrap_test(
    site_diffs_dict: Dict[str, np.ndarray],
    n_resamples: int = 10000,
    seed: int = 42,
    return_distribution: bool = False,
):
    """
    Genuine site-clustered hierarchical paired bootstrap:
    Clusters: sites (e.g. CA-LP1, US-Me6, US-UMB)
    Units within cluster: physical windows.
    In each replicate:
    1. Sample sites with replacement.
    2. Within each selected site, sample windows with replacement.
    3. Compute replicate mean difference.

    Returns:
        bootstrap p-value, (ci_low, ci_high), sample mean difference
        (and, when return_distribution=True, the bootstrap mean distribution).

    Repair note (audit issues E5/E12): the reported p-value is the *percentile*
    bootstrap p-value

        p = 2 * min( P(mean* <= 0), P(mean* >= 0) )

    computed from the SAME bootstrap distribution that yields the percentile
    confidence interval. This guarantees the CI and the p-value can never
    contradict each other (previously the p-value was computed from a
    null-centred distribution while the CI was a percentile interval, which
    produced rows whose 95% CI excluded zero while p > 0.05).
    """
    sites = list(site_diffs_dict.keys())
    if len(sites) == 0:
        return (np.nan, (np.nan, np.nan), np.nan) if not return_distribution \
            else (np.nan, (np.nan, np.nan), np.nan, np.array([]))

    all_diffs = np.concatenate([site_diffs_dict[s] for s in sites])
    mean_diff = float(np.mean(all_diffs))

    rng = np.random.default_rng(seed)
    n_sites = len(sites)

    boot_means = np.zeros(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        resampled_site_indices = rng.integers(0, n_sites, size=n_sites)
        rep_diffs = []
        for s_idx in resampled_site_indices:
            site_key = sites[s_idx]
            site_vals = site_diffs_dict[site_key]
            n_w = len(site_vals)
            win_idx = rng.integers(0, n_w, size=n_w)
            rep_diffs.append(site_vals[win_idx])
        boot_means[b] = np.mean(np.concatenate(rep_diffs))

    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    # Percentile bootstrap p-value: consistent with the reported percentile CI.
    p_left = float(np.mean(boot_means <= 0.0))
    p_right = float(np.mean(boot_means >= 0.0))
    p_val = min(1.0, 2.0 * min(p_left, p_right))
    # Resolution floor: with B resamples the smallest attainable non-zero value
    # is 1/B, so 0.0 is reported as "< 1/B" by the reporting layer.

    if return_distribution:
        return p_val, (ci_low, ci_high), mean_diff, boot_means
    return p_val, (ci_low, ci_high), mean_diff


def compute_cohens_d(diffs: np.ndarray) -> float:
    """Computes paired Cohen's d effect size."""
    diffs = np.asarray(diffs, dtype=np.float64)
    std = float(np.std(diffs, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(diffs) / std)


def holm_bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05,
) -> List[Dict[str, float]]:
    """
    Applies Holm-Bonferroni step-down procedure to a list of p-values.
    Returns list of dicts with original p_val, adjusted_alpha, and rejected boolean.
    """
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    results = [None] * m

    reject_running = True
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj_alpha = alpha / (m - rank)
        if reject_running and (p_val <= adj_alpha):
            rejected = True
        else:
            rejected = False
            reject_running = False

        results[orig_idx] = {
            "p_value": float(p_val),
            "rank": rank + 1,
            "adjusted_alpha": float(adj_alpha),
            "significant": rejected,
        }

    return results


def run_statistical_comparison_panel(
    candidate_errors: np.ndarray,
    baseline_errors_dict: Dict[str, np.ndarray],
    alpha: float = 0.05,
    n_resamples: int = 10000,
) -> Dict[str, Dict]:
    """
    Runs full statistical comparison between candidate model and all baselines.
    candidate_errors: (N_windows,) float array of window NRMSE or MAE
    baseline_errors_dict: dict of baseline_name -> (N_windows,) error array
    """
    comparisons = {}
    p_vals_for_correction = []
    baseline_names = []

    for name, b_errs in baseline_errors_dict.items():
        diffs = b_errs - candidate_errors  # positive = candidate is better
        p_boot, (ci_l, ci_h), mean_diff = paired_bootstrap_test(diffs, n_resamples=n_resamples)

        try:
            # Wilcoxon signed-rank test
            w_stat, p_wilcoxon = stats.wilcoxon(b_errs, candidate_errors, alternative="two-sided")
        except Exception:
            w_stat, p_wilcoxon = np.nan, np.nan

        d = compute_cohens_d(diffs)

        comparisons[name] = {
            "mean_difference": mean_diff,
            "ci_95": [ci_l, ci_h],
            "bootstrap_p": p_boot,
            "wilcoxon_stat": float(w_stat) if not np.isnan(w_stat) else None,
            "wilcoxon_p": float(p_wilcoxon) if not np.isnan(p_wilcoxon) else None,
            "cohens_d": d,
        }
        baseline_names.append(name)
        p_vals_for_correction.append(p_boot if not np.isnan(p_boot) else 1.0)

    # Multiplicity correction
    hb_results = holm_bonferroni_correction(p_vals_for_correction, alpha=alpha)
    for name, hb in zip(baseline_names, hb_results):
        comparisons[name]["holm_bonferroni"] = hb

    return comparisons
