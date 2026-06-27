"""
tests/test_calibration_metrics.py
Run with: python tests/test_calibration_metrics.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from exchange_twin.calibration.metrics import (
    compare_distributions, bonferroni_corrected_alpha,
    compute_spread_series, compute_arrival_intensity_series, compute_fill_to_cancel_ratio,
)


def test_identical_distributions_pass():
    rng = np.random.default_rng(42)
    real = rng.normal(0, 1, size=5000)
    synth = rng.normal(0, 1, size=5000)  # same distribution, different draw
    result = compare_distributions(real, synth, "test_metric")
    assert result.passes, f"expected pass for identical distributions, got p={result.ks_pvalue}"
    assert result.wasserstein_distance < 0.1  # should be small for same-distribution draws


def test_clearly_different_distributions_fail():
    rng = np.random.default_rng(42)
    real = rng.normal(0, 1, size=5000)
    synth = rng.normal(5, 1, size=5000)  # shifted mean -- obviously different
    result = compare_distributions(real, synth, "test_metric")
    assert not result.passes, "expected fail (reject H0) for clearly different distributions"
    assert result.wasserstein_distance > 3.0  # shift of 5 should produce large EMD


def test_bonferroni_correction_shrinks_alpha():
    a = bonferroni_corrected_alpha(0.05, 4)
    assert abs(a - 0.0125) < 1e-9


def test_nan_inputs_raise():
    real = np.array([1.0, 2.0, np.nan, 3.0])
    synth = np.array([1.0, 2.0, 3.0])
    try:
        compare_distributions(real, synth, "test_metric")
        assert False, "expected ValueError on NaN input"
    except ValueError:
        pass


def test_spread_series_basic():
    bids = np.array([100.0, 100.5, 99.0])
    asks = np.array([100.2, 101.0, 99.5])
    spreads = compute_spread_series(bids, asks)
    assert np.allclose(spreads, [0.2, 0.5, 0.5])


def test_arrival_intensity_counts():
    # events every 100ns for 1000ns, window of 200ns -> should bin into ~5 windows
    ts = np.arange(0, 1000, 100)
    intensity = compute_arrival_intensity_series(ts, window_ns=200)
    assert intensity.sum() == len(ts)
    assert len(intensity) >= 4


def test_fill_to_cancel_edge_cases():
    assert compute_fill_to_cancel_ratio(0, 0) != compute_fill_to_cancel_ratio(0, 0)  # NaN != NaN
    assert compute_fill_to_cancel_ratio(5, 0) == float("inf")
    assert compute_fill_to_cancel_ratio(2, 4) == 0.5


if __name__ == "__main__":
    import inspect
    test_fns = [obj for name, obj in list(globals().items()) if name.startswith("test_") and inspect.isfunction(obj)]
    failures = 0
    for fn in test_fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            failures += 1
            print(f"ERROR {fn.__name__}: {e!r}")
    print(f"\n{len(test_fns) - failures}/{len(test_fns)} passed")
    sys.exit(1 if failures else 0)
