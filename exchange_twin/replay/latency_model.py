"""
exchange_twin.replay.latency_model
=====================================
STATUS: THE SAMPLING MECHANISM IS COMPLETE AND CORRECT. THE SPECIFIC
DISTRIBUTION PARAMETERS ARE NOT -- READ THIS BEFORE TRUSTING THE NUMBERS.

The spec asks for jitter "sampled from empirical log-normal jitter
distributions matching AWS ap-northeast-1 to Binance matching engine
profiles." The log-normal sampling mechanism below is real and correct.
The specific (mu, sigma) parameters are NOT derived from any actual
measurement -- I have no access to real AWS-to-Binance latency telemetry,
and inventing specific numbers and presenting them as "empirically
calibrated" would be fabricating data and is exactly the kind of false
confidence this project explicitly should not produce.

What you get instead: a fully working LogNormalLatencyModel class with a
sensible, clearly-labeled DEFAULT_PLACEHOLDER_PARAMS (documented as a
placeholder, order-of-magnitude-only guess based on widely-published,
non-Binance-specific colo latency figures), plus a `fit_from_samples`
method so that once you have real round-trip latency measurements (e.g.
from your own probe orders, or from a latency-monitoring vendor), you can
calibrate this model correctly to real data with one call. That's the
honest version of "empirically calibrated": the code that does the
calibration is real; the placeholder numbers are explicitly not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LogNormalParams:
    mu: float     # mean of the underlying normal (in log-space)
    sigma: float  # std of the underlying normal (in log-space)

    def mean_latency_ns(self) -> float:
        return float(np.exp(self.mu + (self.sigma ** 2) / 2.0))

    def median_latency_ns(self) -> float:
        return float(np.exp(self.mu))


# PLACEHOLDER -- NOT derived from real Binance/AWS measurements. Order of
# magnitude only, loosely consistent with publicly discussed colo-to-colo
# inter-region latencies in the 1-5ms range for ap-northeast-1-class
# routes; treat as a stand-in until you call fit_from_samples() with real
# data. Median ~2ms, with a long right tail (occasional much slower hops).
DEFAULT_PLACEHOLDER_PARAMS = LogNormalParams(mu=np.log(2_000_000), sigma=0.5)  # ns


class LogNormalLatencyModel:
    """Samples network transport latency (in nanoseconds) for one
    order-action leg (e.g. agent -> exchange for an Insert/Cancel/Amend)
    from a log-normal distribution. Construct with explicit params (best:
    fit_from_samples on your own measured data) or fall back to the
    clearly-labeled placeholder.
    """

    def __init__(self, params: LogNormalParams = DEFAULT_PLACEHOLDER_PARAMS, rng: np.random.Generator | None = None) -> None:
        self.params = params
        self._rng = rng if rng is not None else np.random.default_rng()

    def sample_ns(self, n: int = 1) -> np.ndarray:
        """Draw n latency samples in nanoseconds. Uses the standard
        transform: if X ~ LogNormal(mu, sigma), then X = exp(mu + sigma*Z)
        for Z ~ N(0,1)."""
        z = self._rng.standard_normal(n)
        return np.exp(self.params.mu + self.params.sigma * z)

    def sample_one_ns(self) -> float:
        return float(self.sample_ns(1)[0])

    @staticmethod
    def fit_from_samples(observed_latencies_ns: np.ndarray) -> "LogNormalParams":
        """Maximum-likelihood fit of a log-normal distribution to observed
        round-trip (or one-way, whatever you measured) latency samples.
        For a log-normal, the MLE is exactly: mu_hat = mean(log(x)),
        sigma_hat = std(log(x), ddof=0) -- this is exact, not an
        approximation, because log(X) for log-normal X is itself normal,
        and the normal MLE is the sample mean/std of the transformed data.
        """
        x = np.asarray(observed_latencies_ns, dtype=np.float64)
        if np.any(x <= 0):
            raise ValueError("all latency samples must be strictly positive (log-normal support is (0, inf))")
        if len(x) < 2:
            raise ValueError("need at least 2 samples to fit sigma")
        log_x = np.log(x)
        mu_hat = float(log_x.mean())
        sigma_hat = float(log_x.std(ddof=0))
        return LogNormalParams(mu=mu_hat, sigma=sigma_hat)
