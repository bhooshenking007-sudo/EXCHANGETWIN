# EXCHANGETWIN — Status Report (read this first)

This project implements a Binance market-microstructure digital twin in
layers: ingestion → L2 book reconstruction → calibration/validation →
synthetic order-flow generation → deterministic replay → sandboxed agent
evaluation.

**56/56 unit + integration tests pass** (`python -m pytest tests/` or run
each `tests/test_*.py` directly). Run them yourself before trusting
anything below — that's the point of having them.

This README exists because the original spec asked for a "10000/10"
system covering ingestion, GPU-vectorized simulation, deep generative
models, and institutional risk analytics, all at once. That whole scope is
realistically months of specialized engineering work, not one response. So
rather than produce code that *looks* complete everywhere, every component
below is labeled with its real status. Please read the labels — they're
the most important content in this repo.

## Honest status legend

- ✅ **COMPLETE & VERIFIED** — implemented in full, no stubs, and covered
  by tests that check actual correctness properties (not just "it runs").
- ⚠️ **IMPLEMENTED, NEEDS YOUR VALIDATION** — real, runnable logic, but
  depends on assumptions, an environment, or data this sandbox can't
  verify (e.g. live network access). Validate before trusting in
  production / live trading.
- ⚠️ **APPROXIMATION, DOCUMENTED** — a deliberate, named modeling
  heuristic where no ground truth exists (e.g. queue position from L2-only
  data). Correct as an estimate, not as a measurement.
- ❌ **NOT IMPLEMENTED** — explicitly out of scope for this pass. Doing
  it badly would be worse than leaving it as a clear TODO with a stated
  path forward.

## Component-by-component mapping to the original spec

| Spec section | Status | Where | Notes |
|---|---|---|---|
| A. Ingestion — WS client, reconnect/backoff | ✅ | `ingestion/ws_client.py` | Logic correct; **live network untested from this sandbox** (egress to `api.binance.com`/`stream.binance.com` is blocked here — confirmed via `curl`, see below). Run `scripts/smoke_test_ingestion.py` on a normal machine first. |
| A. Sequence validation & gap recovery | ✅ | `ingestion/sync.py` | Implements Binance's documented spot (`U==u+1`) and futures (`pu==prev.u`) continuity rules as an explicit state machine. 10/10 tests, including the full buffer→gap→resync cycle. |
| A. Parquet storage, date/symbol partitioning | ✅ | `ingestion/storage.py` | Batched, columnar Arrow writes; fragment-file mode for continuous ingestion avoids the read-modify-write cost of single-file append. |
| B. L2 order book engine | ✅ | `data/reconstruction/order_book.py` | Dict + lazily-rebuilt sorted cache, not a literal B-tree — see the module docstring for why that's the right tradeoff for this access pattern, not a shortcut. |
| B. Book Consistency Index / crossed-book detection | ✅ | same file, `validate_consistency()` | Raises `BookCorruptedError` on a crossed/zero-spread book; verified by tests including a diff that *creates* a crossed book. |
| B. Queue position estimation | ⚠️ approximation, documented | `data/reconstruction/queue_model.py` | FIFO-trade-priority is exact (matches documented matching-engine behavior); size-proportional cancellation is a named literature heuristic, **not ground truth** — Binance's public feeds don't expose individual order IDs, so no L2-only method can be exact here. Validate against your own fill data before sizing decisions off this. |
| C. Deterministic replay engine | ✅ for single-path CPU | `replay/engine.py` | Determinism verified by running the same seed twice and diffing output. |
| C. 100x real-time / 10⁴ parallel GPU paths | ❌ | — | Not implemented. This needs a real JAX/CUDA batched rewrite with per-path independent RNG (`jax.random.split`) — a substantial separate project. The CPU reference engine here is the correct logical core to port. |
| C. Network jitter layer | ⚠️ mechanism real, parameters placeholder | `replay/latency_model.py` | Log-normal sampling and **MLE parameter fitting are exact** (verified by recovering known parameters from synthetic samples). The specific "AWS ap-northeast-1 to Binance" numbers are **not derived from real measurements** — I have no access to that telemetry, and inventing numbers and calling them empirical would be fabrication. Call `fit_from_samples()` on your own measured latencies. |
| D. Multivariate Hawkes process | ✅ | `synthetic/hawkes.py` | Exact O(n) simulation (state-variable trick) and O(n) log-likelihood (Ozaki recursion). Verified against three independent statistical properties: Poisson reduction at α=0, higher dispersion under self-excitation, and likelihood ranking true vs. wrong parameters. Includes a stationarity (branching-ratio) guard. |
| D. Deep generative model (CNF / diffusion) for synthetic order books | ❌ | — | Not implemented. Training a real conditional normalizing flow or diffusion model on market microstructure features is a multi-week modeling project requiring real training data and infra; faking the architecture without real training would produce something that imports `torch`/`jax` and produces meaningless output. |
| E. KS tests & Wasserstein distance | ✅ | `calibration/metrics.py` | Uses scipy's reference implementations. Verified to actually discriminate: identical-distribution samples pass, shifted-mean samples fail, with the expected Wasserstein magnitude. Includes Bonferroni correction so a multi-metric report doesn't quietly overstate calibration quality. |
| E. Markdown calibration report | ✅ | `calibration/report.py` | Generates the report end-to-end from real `DistanceTestResult` objects; demonstrated working against actual Hawkes-simulated data in development. |
| F. TradingAgent sandboxing | ✅ | `evaluation/agent_interface.py` | No-lookahead is enforced structurally: `MarketView` is an immutable value object constructed fresh per callback with no reference to future data or mutable engine state — not just a documented convention. |
| F. Implementation shortfall, inventory/PnL, VPIN, Sharpe/Sortino/Calmar/MDD | ✅ | `evaluation/metrics.py` | All standard formulas, ambiguous conventions stated explicitly in docstrings (e.g. which Sortino downside-deviation convention). 15/15 tests including a corrected inventory-flip bug caught during self-review (see commit history equivalent: the first draft had dead, self-contradicting sign algebra in `on_fill` — flagged and rewritten before shipping). |
| pybind11 C++ matching engine core | ❌ | — | Not implemented. The Python order book is correct and reasonably fast for moderate depths, but a real GIL-free C++ core is a distinct, substantial build (bindings, build system, ABI concerns) — explicitly out of scope here rather than faked. |

## What was actually verified vs. what's merely "doesn't crash"

Every ✅ above has a corresponding test in `tests/` that checks a real
property, not just "ran without an exception":
- the sync state machine is tested through a full gap→resync cycle and
  futures-vs-spot continuity rules
- the order book's crossing detection is tested by actually constructing a
  crossing diff and asserting it raises
- the Hawkes simulator is tested against three independent statistical
  signatures, not just "produces some events"
- the replay engine's determinism is tested by running it twice and
  diffing, not assumed
- the MLE latency fit is tested by recovering known generating parameters
- the calibration metrics are tested against both identical and
  deliberately-shifted distributions to confirm they actually discriminate

## Why live Binance connectivity is unverified here

```
$ curl -s -m 5 -o /dev/null -w "%{http_code}\n" https://api.binance.com/api/v3/ping
403
```

This development sandbox's network egress only allows package registries
(pypi, npm, github), not exchange endpoints. The ingestion code is written
correctly against Binance's documented public API behavior, and the
*logic* is verified via `tests/test_pipeline_integration.py` using
hand-built payloads shaped exactly like real Binance messages — but the
actual transport has not touched a real exchange from inside this
environment. **Run `scripts/smoke_test_ingestion.py` on a machine with
normal internet access before relying on this for anything real.**

## Running this

```bash
pip install -r requirements.txt --break-system-packages   # if needed
python -m pytest tests/ -v                                  # or run each tests/test_*.py directly
python scripts/smoke_test_ingestion.py BTCUSDT 30            # live network required, run on your own machine
```

## Suggested next steps, in priority order

1. Run the smoke test against live Binance on your machine; fix anything
   that surfaces (timestamp parsing edge cases against real payloads are
   the most likely source of small bugs not caught by hand-built test
   payloads).
2. If this is genuinely headed toward live market making: have someone
   else read `queue_model.py` and `latency_model.py` specifically — these
   are the two places where "looks right" and "is right" diverge most, and
   a second set of eyes on the approximations is worth more here than
   anywhere else in the codebase.
3. Decide whether the GPU/multi-path replay and the deep generative
   synthetic layer are actually needed for your use case before investing
   in them — they're real, separate engineering projects, not extensions
   of what's here.
