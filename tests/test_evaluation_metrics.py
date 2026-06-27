"""
tests/test_evaluation_metrics.py
Run with: python tests/test_evaluation_metrics.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from exchange_twin.evaluation.metrics import (
    implementation_shortfall, InventoryRiskState, vpin, rolling_vpin,
    sharpe_ratio, sortino_ratio, max_drawdown, calmar_ratio,
)


def test_implementation_shortfall_buy_costs_positive():
    # Decision price 100, filled at 101 on average -> cost (positive) for a buy
    shortfall = implementation_shortfall(decision_price=100.0, fill_prices=np.array([101.0, 101.0]), fill_quantities=np.array([1.0, 1.0]), side=1)
    assert abs(shortfall - 0.01) < 1e-9


def test_implementation_shortfall_sell_costs_positive_when_worse():
    # Decision price 100, sold at 99 on average -> cost (positive) for a sell
    shortfall = implementation_shortfall(decision_price=100.0, fill_prices=np.array([99.0]), fill_quantities=np.array([1.0]), side=-1)
    assert abs(shortfall - 0.01) < 1e-9


def test_implementation_shortfall_favorable_fill_is_negative():
    # Buying cheaper than decision price -> negative cost (a gain)
    shortfall = implementation_shortfall(decision_price=100.0, fill_prices=np.array([99.0]), fill_quantities=np.array([1.0]), side=1)
    assert shortfall < 0


def test_inventory_extend_same_direction():
    state = InventoryRiskState()
    state.on_fill(price=100.0, quantity_signed=2.0)   # buy 2 @ 100
    state.on_fill(price=110.0, quantity_signed=2.0)   # buy 2 @ 110
    assert abs(state.inventory - 4.0) < 1e-9
    assert abs(state.avg_entry_price - 105.0) < 1e-9   # VWAP of 100,100,110,110
    assert state.realized_pnl == 0.0


def test_inventory_partial_close_realizes_pnl_correctly():
    state = InventoryRiskState()
    state.on_fill(price=100.0, quantity_signed=4.0)   # long 4 @ 100
    state.on_fill(price=110.0, quantity_signed=-2.0)  # sell 2 @ 110 -> realize (110-100)*2 = 20
    assert abs(state.realized_pnl - 20.0) < 1e-9
    assert abs(state.inventory - 2.0) < 1e-9
    assert abs(state.avg_entry_price - 100.0) < 1e-9  # unchanged for remaining position


def test_inventory_flip_direction():
    state = InventoryRiskState()
    state.on_fill(price=100.0, quantity_signed=2.0)    # long 2 @ 100
    state.on_fill(price=90.0, quantity_signed=-5.0)    # sell 5: closes 2 long (realize (90-100)*2=-20), opens short 3 @ 90
    assert abs(state.realized_pnl - (-20.0)) < 1e-9
    assert abs(state.inventory - (-3.0)) < 1e-9
    assert abs(state.avg_entry_price - 90.0) < 1e-9


def test_inventory_close_to_flat_resets_avg_entry():
    state = InventoryRiskState()
    state.on_fill(price=100.0, quantity_signed=3.0)
    state.on_fill(price=105.0, quantity_signed=-3.0)  # exactly closes
    assert abs(state.inventory) < 1e-9
    assert state.avg_entry_price == 0.0
    assert abs(state.realized_pnl - 15.0) < 1e-9


def test_mark_to_market_pnl():
    state = InventoryRiskState()
    state.on_fill(price=100.0, quantity_signed=2.0)
    mtm = state.mark_to_market_pnl(current_price=110.0)
    assert abs(mtm - 20.0) < 1e-9  # 2 units * (110-100), no realized pnl yet


def test_vpin_basic_bounds():
    buy = np.array([10.0, 5.0, 8.0])
    sell = np.array([10.0, 15.0, 2.0])
    result = vpin(buy, sell)
    assert np.all(result >= 0) and np.all(result <= 1.0001)
    assert abs(result[0] - 0.0) < 1e-9  # perfectly balanced bucket -> VPIN 0
    assert abs(result[1] - (10/20)) < 1e-9


def test_rolling_vpin_window():
    buy = np.array([10.0, 10.0, 10.0, 0.0, 20.0])
    sell = np.array([10.0, 10.0, 10.0, 20.0, 0.0])
    result = rolling_vpin(buy, sell, window=2)
    assert np.isnan(result[0])  # not enough history
    assert abs(result[1] - 0.0) < 1e-9  # buckets 0,1 perfectly balanced
    assert abs(result[4] - 1.0) < 1e-9  # buckets 3,4: |0-20|+|20-0| / (20+20) = 1.0


def test_sharpe_known_case():
    # Constant positive return with tiny noise -> very high Sharpe; verify sign and magnitude order
    rng = np.random.default_rng(0)
    returns = 0.001 + rng.normal(0, 0.0001, size=252)
    sr = sharpe_ratio(returns, periods_per_year=252)
    assert sr > 5.0  # should be a very high Sharpe for low-vol positive drift


def test_sharpe_zero_for_zero_mean():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.01, size=1000)
    sr = sharpe_ratio(returns, periods_per_year=252)
    assert abs(sr) < 1.0  # should be close to 0, not exactly 0 due to finite sample


def test_sortino_higher_than_sharpe_for_positively_skewed_returns():
    # Returns with rare large upside, frequent small downside -- downside
    # deviation should be smaller than full std, so Sortino > Sharpe.
    rng = np.random.default_rng(2)
    downside = rng.normal(-0.001, 0.001, size=950)
    upside = rng.normal(0.05, 0.01, size=50)
    returns = np.concatenate([downside, upside])
    sr = sharpe_ratio(returns, periods_per_year=252)
    sortino = sortino_ratio(returns, periods_per_year=252)
    assert sortino > sr


def test_max_drawdown_simple_case():
    equity = np.array([100.0, 120.0, 90.0, 95.0, 130.0])
    mdd = max_drawdown(equity)
    assert abs(mdd - (120 - 90) / 120) < 1e-9


def test_calmar_ratio_basic():
    equity = np.array([100.0, 110.0, 90.0, 120.0])
    returns = np.diff(equity) / equity[:-1]
    cr = calmar_ratio(returns, equity, periods_per_year=252)
    mdd = max_drawdown(equity)
    expected = (returns.mean() * 252) / mdd
    assert abs(cr - expected) < 1e-9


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
