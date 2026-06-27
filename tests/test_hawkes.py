"""
tests/test_hawkes.py
Run with: python tests/test_hawkes.py

These tests check the Hawkes implementation against known analytical
properties, not just "it runs without crashing":
  1. A Hawkes process with alpha=0 (no self-excitation) degenerates to a
     pure Poisson process -- its empirical rate should match mu, and its
     inter-arrival times should be exponentially distributed.
  2. The branching-ratio stationarity guard correctly rejects unstable
     parameterizations.
  3. The log-likelihood is higher for the true generating parameters than
     for a clearly wrong parameterization, on data generated from the true
     parameters (a basic sanity check any correct likelihood must satisfy).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy import stats

from exchange_twin.synthetic.hawkes import HawkesParams, simulate_hawkes, hawkes_log_likelihood


def test_zero_excitation_reduces_to_poisson():
    mu = np.array([2.0])
    alpha = np.array([[0.0]])
    beta = np.array([[1.0]])
    params = HawkesParams(mu=mu, alpha=alpha, beta=beta)

    t_max = 2000.0
    times, types = simulate_hawkes(params, t_max=t_max, seed=7)

    empirical_rate = len(times) / t_max
    assert abs(empirical_rate - 2.0) < 0.15, f"expected rate ~2.0, got {empirical_rate}"

    inter_arrivals = np.diff(times)
    # KS test against Exp(mu) -- pure Poisson inter-arrivals are exponential.
    ks_stat, p_value = stats.kstest(inter_arrivals, "expon", args=(0, 1.0 / 2.0))
    assert p_value > 0.01, f"inter-arrivals should look exponential for alpha=0, got p={p_value}"


def test_self_excitation_increases_clustering():
    # Compare a pure-Poisson process to a strongly self-exciting one with
    # the SAME long-run mean rate; the self-exciting one should show
    # heavier clustering (lower minimum inter-arrival times / higher
    # variance of counts in fixed windows) -- this is the actual defining
    # behavior Hawkes processes are used to capture (the user's spec calls
    # it "endogenous order arrival clustering").
    mu_poisson = np.array([2.0])
    poisson_params = HawkesParams(mu=mu_poisson, alpha=np.array([[0.0]]), beta=np.array([[1.0]]))

    # branching ratio alpha/beta = 0.7 -> stable, but strongly clustering;
    # baseline mu lowered so long-run rate stays comparable (long-run rate
    # for stable Hawkes = mu / (1 - alpha/beta))
    branching_ratio = 0.7
    mu_hawkes = np.array([2.0 * (1 - branching_ratio)])
    hawkes_params = HawkesParams(mu=mu_hawkes, alpha=np.array([[0.7]]), beta=np.array([[1.0]]))

    t_max = 3000.0
    t_p, _ = simulate_hawkes(poisson_params, t_max=t_max, seed=1)
    t_h, _ = simulate_hawkes(hawkes_params, t_max=t_max, seed=1)

    # Compare variance of event counts in fixed windows -- Hawkes
    # clustering should show higher variance-to-mean ratio (index of
    # dispersion) than Poisson, where index of dispersion = 1 in theory.
    window = 10.0
    bins = np.arange(0, t_max, window)
    counts_p, _ = np.histogram(t_p, bins=bins)
    counts_h, _ = np.histogram(t_h, bins=bins)

    dispersion_p = counts_p.var() / counts_p.mean()
    dispersion_h = counts_h.var() / counts_h.mean()

    assert dispersion_h > dispersion_p * 1.5, (
        f"expected Hawkes process to show clearly higher dispersion than Poisson "
        f"(clustering), got dispersion_poisson={dispersion_p:.3f}, dispersion_hawkes={dispersion_h:.3f}"
    )


def test_unstable_branching_ratio_rejected():
    mu = np.array([1.0])
    alpha = np.array([[1.5]])
    beta = np.array([[1.0]])  # branching ratio 1.5 -- explosive
    try:
        HawkesParams(mu=mu, alpha=alpha, beta=beta)
        assert False, "expected ValueError for branching ratio >= 1"
    except ValueError as e:
        assert "branching ratio" in str(e)


def test_log_likelihood_prefers_true_params():
    true_mu = np.array([1.0])
    true_alpha = np.array([[0.5]])
    true_beta = np.array([[2.0]])
    true_params = HawkesParams(mu=true_mu, alpha=true_alpha, beta=true_beta)

    t_max = 5000.0
    times, types = simulate_hawkes(true_params, t_max=t_max, seed=99)
    assert len(times) > 100, "need enough events for a meaningful likelihood comparison"

    ll_true = hawkes_log_likelihood(true_params, times, types, t_max)

    wrong_params = HawkesParams(mu=np.array([0.1]), alpha=np.array([[0.05]]), beta=np.array([[2.0]]))
    ll_wrong = hawkes_log_likelihood(wrong_params, times, types, t_max)

    assert ll_true > ll_wrong, f"true params should have higher likelihood: ll_true={ll_true}, ll_wrong={ll_wrong}"


def test_bivariate_cross_excitation_runs_and_respects_shapes():
    mu = np.array([1.0, 1.0])
    alpha = np.array([[0.3, 0.2], [0.1, 0.3]])
    beta = np.array([[1.0, 1.0], [1.0, 1.0]])
    params = HawkesParams(mu=mu, alpha=alpha, beta=beta)
    times, types = simulate_hawkes(params, t_max=500.0, seed=3)
    assert len(times) == len(types)
    assert set(np.unique(types)).issubset({0, 1})
    assert np.all(np.diff(times) >= 0), "event times must be sorted ascending"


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
