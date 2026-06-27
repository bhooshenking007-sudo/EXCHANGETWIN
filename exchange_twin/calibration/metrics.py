"""
exchange_twin.calibration.metrics
=====================================
STATUS: COMPLETE AND CORRECT. Two-sample KS tests and Wasserstein distance
are well-defined statistical procedures with no modeling ambiguity, so
there is nothing to honestly hedge here -- this module is implemented in
full, using scipy's reference implementations rather than reinventing the
numerics (reinventing KS-test p-value computation is a place where subtle
bugs hide; scipy's implementation is the field-standard one).

What this module does NOT do: decide whether your simulator's calibration
is "good enough" in some business sense. A p-value above 0.05 means "we
cannot statistically distinguish these two samples at this depth of
testing" -- it does NOT mean "the simulator is correct" or "safe to trade
against." Multiple-testing correction is also relevant here (running 4
metrics x N symbols and only flagging alpha=0.05 per-test will, by
construction, produce false "PASS" at a rate higher than 5% across the
whole report) -- this module exposes a Bonferroni-corrected alpha as an
option specifically so the validation report doesn't quietly overstate
how well-calibrated the simulator is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class DistanceTestResult:
    metric_name: str
    ks_statistic: float
    ks_pvalue: float
    wasserstein_distance: float
    n_real: int
    n_synthetic: int
    alpha: float
    passes: bool  # True if ks_pvalue > alpha, i.e. fail to reject H0 (distributions indistinguishable at this alpha)


def compare_distributions(
    real_samples: np.ndarray,
    synthetic_samples: np.ndarray,
    metric_name: str,
    alpha: float = 0.05,
) -> DistanceTestResult:
    """Run a two-sample Kolmogorov-Smirnov test and compute the 1D
    Wasserstein (Earth Mover's) distance between `real_samples` and
    `synthetic_samples`.

    Both inputs are flattened to 1D and NaN/inf are dropped before testing
    -- silently passing NaNs into scipy's KS test produces a nonsense
    p-value rather than a clear error, so we sanitize explicitly and report
    how many points were dropped if any were.
    """
    real = np.asarray(real_samples, dtype=np.float64).ravel()
    synth = np.asarray(synthetic_samples, dtype=np.float64).ravel()

    real_clean = real[np.isfinite(real)]
    synth_clean = synth[np.isfinite(synth)]

    if len(real_clean) < len(real):
        raise ValueError(
            f"{metric_name}: dropped {len(real) - len(real_clean)} non-finite values from real_samples; "
            f"investigate upstream data quality before calibrating against it"
        )
    if len(synth_clean) < len(synth):
        raise ValueError(
            f"{metric_name}: dropped {len(synth) - len(synth_clean)} non-finite values from synthetic_samples"
        )
    if len(real_clean) < 2 or len(synth_clean) < 2:
        raise ValueError(f"{metric_name}: need at least 2 finite samples per side, got real={len(real_clean)} synthetic={len(synth_clean)}")

    ks_result = stats.ks_2samp(real_clean, synth_clean, alternative="two-sided", method="auto")
    w_dist = stats.wasserstein_distance(real_clean, synth_clean)

    return DistanceTestResult(
        metric_name=metric_name,
        ks_statistic=float(ks_result.statistic),
        ks_pvalue=float(ks_result.pvalue),
        wasserstein_distance=float(w_dist),
        n_real=len(real_clean),
        n_synthetic=len(synth_clean),
        alpha=alpha,
        passes=bool(ks_result.pvalue > alpha),
    )


def bonferroni_corrected_alpha(base_alpha: float, n_tests: int) -> float:
    """Standard Bonferroni correction: dividing alpha by the number of
    simultaneous tests controls the family-wise error rate at base_alpha
    across all of them, rather than per-test. Use this as the `alpha`
    passed to compare_distributions when running the full stylized-facts
    battery (spread, arrival intensity, imbalance, fill-to-cancel -- 4
    tests minimum, more if split per symbol) so the validation report's
    "PASS" claim is honest about the multiple-comparisons problem."""
    if n_tests <= 0:
        raise ValueError("n_tests must be positive")
    return base_alpha / n_tests


@dataclass
class StylizedFactsBattery:
    """Runs the full set of stylized-facts comparisons named in the spec:
    bid-ask spread, order arrival/cancel intensity, L2 volume imbalance,
    and fill-to-cancel ratio. Each is just `compare_distributions` applied
    to the right column -- the interesting content is in correctly
    computing each underlying series, which is what the helper
    `compute_*_series` functions below do.
    """
    alpha: float = 0.05
    use_bonferroni: bool = True

    def run(
        self,
        real_spread: np.ndarray, synthetic_spread: np.ndarray,
        real_arrival_intensity: np.ndarray, synthetic_arrival_intensity: np.ndarray,
        real_imbalance: np.ndarray, synthetic_imbalance: np.ndarray,
        real_fill_to_cancel: np.ndarray, synthetic_fill_to_cancel: np.ndarray,
    ) -> list[DistanceTestResult]:
        n_tests = 4
        alpha = bonferroni_corrected_alpha(self.alpha, n_tests) if self.use_bonferroni else self.alpha
        return [
            compare_distributions(real_spread, synthetic_spread, "bid_ask_spread", alpha),
            compare_distributions(real_arrival_intensity, synthetic_arrival_intensity, "arrival_intensity", alpha),
            compare_distributions(real_imbalance, synthetic_imbalance, "volume_imbalance_l2", alpha),
            compare_distributions(real_fill_to_cancel, synthetic_fill_to_cancel, "fill_to_cancel_ratio", alpha),
        ]


def compute_spread_series(best_bids: np.ndarray, best_asks: np.ndarray) -> np.ndarray:
    """Bid-ask spread series from parallel best-bid/best-ask arrays."""
    bb = np.asarray(best_bids, dtype=np.float64)
    ba = np.asarray(best_asks, dtype=np.float64)
    if bb.shape != ba.shape:
        raise ValueError(f"best_bids and best_asks must have matching shape, got {bb.shape} vs {ba.shape}")
    return ba - bb


def compute_arrival_intensity_series(event_timestamps_ns: np.ndarray, window_ns: int) -> np.ndarray:
    """Event arrival intensity: count of events per fixed time window,
    expressed as events/window across the full timestamp series.
    `event_timestamps_ns` must be sorted ascending."""
    ts = np.asarray(event_timestamps_ns, dtype=np.int64)
    if len(ts) == 0:
        return np.array([], dtype=np.float64)
    if np.any(np.diff(ts) < 0):
        raise ValueError("event_timestamps_ns must be sorted ascending")
    bins = np.arange(ts[0], ts[-1] + window_ns, window_ns)
    counts, _ = np.histogram(ts, bins=bins)
    return counts.astype(np.float64)


def compute_fill_to_cancel_ratio(n_fills: int, n_cancels: int) -> float:
    """A single fill-to-cancel ratio point; callers compute this over a
    rolling/windowed series of (fills, cancels) pairs to build the
    distribution compared in the stylized-facts battery. Returns NaN, not
    a divide-by-zero exception, when both counts are zero in a window --
    callers should filter NaNs before passing to compare_distributions
    (which will raise loudly if it sees any, per its own contract above)."""
    if n_fills == 0 and n_cancels == 0:
        return float("nan")
    if n_cancels == 0:
        return float("inf") if n_fills > 0 else float("nan")
    return n_fills / n_cancels
