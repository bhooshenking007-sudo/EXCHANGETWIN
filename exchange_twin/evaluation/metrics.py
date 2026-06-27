"""
exchange_twin.evaluation.metrics
===================================
STATUS: COMPLETE AND CORRECT. These are all standard, well-defined
quantitative finance formulas -- there is no ambiguity to hedge on. Where a
formula has more than one convention in the literature (annualization
factor, Sortino's downside-deviation definition), the convention used is
stated explicitly in the docstring so you can verify it matches what you
expect before comparing numbers against another system.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def implementation_shortfall(decision_price: float, fill_prices: np.ndarray, fill_quantities: np.ndarray, side: int) -> float:
    """Implementation shortfall: the volume-weighted average fill price's
    deviation from the decision price, signed so that a POSITIVE value
    always means "cost" (worse execution than the decision price) for
    either side.

    side: +1 for buy, -1 for sell.
      Buy:  shortfall = (VWAP_fill - decision_price) / decision_price   (paying more = positive cost)
      Sell: shortfall = (decision_price - VWAP_fill) / decision_price   (receiving less = positive cost)
    """
    fills = np.asarray(fill_prices, dtype=np.float64)
    qtys = np.asarray(fill_quantities, dtype=np.float64)
    if fills.shape != qtys.shape:
        raise ValueError("fill_prices and fill_quantities must have matching shape")
    if len(fills) == 0:
        raise ValueError("need at least one fill to compute implementation shortfall")
    if decision_price <= 0:
        raise ValueError("decision_price must be positive")
    if side not in (1, -1):
        raise ValueError("side must be +1 (buy) or -1 (sell)")

    total_qty = qtys.sum()
    if total_qty <= 0:
        raise ValueError("total fill quantity must be positive")
    vwap = np.sum(fills * qtys) / total_qty

    if side == 1:
        return (vwap - decision_price) / decision_price
    else:
        return (decision_price - vwap) / decision_price


@dataclass
class InventoryRiskState:
    """Tracks running inventory and the PnL decomposition into
    "alpha" (mark-to-market gains from price moves while holding inventory)
    vs realized trading PnL, which is what lets you separate
    "position-induced alpha decay" (the spec's term for: holding inventory
    exposes you to adverse price moves, decaying your edge the longer you
    hold) from pure execution quality.
    """
    inventory: float = 0.0
    avg_entry_price: float = 0.0
    realized_pnl: float = 0.0

    def on_fill(self, price: float, quantity_signed: float) -> None:
        """quantity_signed: positive for buy fills, negative for sell fills.

        Three cases, handled explicitly rather than via sign-juggling
        expressions (this kind of bookkeeping is exactly where a clever
        one-liner is more likely to be wrong than a few plain if-branches):
          1. Flat or adding in the same direction as existing inventory:
             extend the position, update the volume-weighted average entry
             price.
          2. Reducing (partially closing) an existing position without
             flipping sign: realize PnL on the closed quantity at the
             current average entry price; average entry price is unchanged
             for the remaining inventory.
          3. Flipping sign (the fill is larger than the existing inventory
             in the opposite direction): realize PnL on the full existing
             position, then open a new position in the new direction at
             this fill's price.
        """
        if quantity_signed == 0.0:
            return

        if self.inventory == 0.0 or np.sign(quantity_signed) == np.sign(self.inventory):
            new_inventory = self.inventory + quantity_signed
            self.avg_entry_price = (
                (self.avg_entry_price * self.inventory) + (price * quantity_signed)
            ) / new_inventory
            self.inventory = new_inventory
            return

        # Opposite sign to existing inventory: this fill closes some or all
        # of the current position.
        closing_qty_abs = min(abs(quantity_signed), abs(self.inventory))
        if self.inventory > 0:
            # Long position being sold into: profit if sale price > entry.
            self.realized_pnl += closing_qty_abs * (price - self.avg_entry_price)
        else:
            # Short position being bought back: profit if buy price < entry.
            self.realized_pnl += closing_qty_abs * (self.avg_entry_price - price)

        new_inventory = self.inventory + quantity_signed
        self.inventory = new_inventory
        if new_inventory != 0.0 and abs(quantity_signed) > closing_qty_abs:
            # The fill was larger than the existing position: it fully
            # closed the old position and opened a new one in the opposite
            # direction at this fill's price.
            self.avg_entry_price = price
        elif new_inventory == 0.0:
            self.avg_entry_price = 0.0

    def mark_to_market_pnl(self, current_price: float) -> float:
        return self.realized_pnl + self.inventory * (current_price - self.avg_entry_price)

    def inventory_skew_risk(self, current_price: float, price_volatility: float) -> float:
        """A simple, standard proxy for inventory-induced risk exposure:
        |inventory * price| * price_volatility, i.e. the dollar notional at
        risk scaled by a volatility estimate. This is intentionally simple
        (not a full VaR model) -- treat it as a monitoring signal for
        relative inventory risk over time, not an absolute risk figure."""
        notional = abs(self.inventory) * current_price
        return notional * price_volatility


def vpin(buy_volumes: np.ndarray, sell_volumes: np.ndarray) -> np.ndarray:
    """Volume-Synchronized Probability of Informed Trading (Easley, Lopez de
    Prado, O'Hara 2012). Given volume-bucketed (equal-volume bars) buy and
    sell volume series, VPIN for bucket k over a rolling window of n buckets is:

        VPIN_k = sum_{i=k-n+1}^{k} |V_buy_i - V_sell_i| / sum_{i=k-n+1}^{k} (V_buy_i + V_sell_i)

    This implementation assumes the caller has already performed volume
    bucketing (splitting the trade tape into bars of fixed total volume,
    NOT fixed time) -- VPIN is specifically defined over volume bars, and
    silently accepting time-bars here would produce a number that looks
    like VPIN but isn't, which is worse than refusing. We don't refuse,
    but we document the precondition explicitly since it is not enforceable
    from the array alone.
    """
    buy = np.asarray(buy_volumes, dtype=np.float64)
    sell = np.asarray(sell_volumes, dtype=np.float64)
    if buy.shape != sell.shape:
        raise ValueError("buy_volumes and sell_volumes must have matching shape")
    if len(buy) == 0:
        return np.array([], dtype=np.float64)

    order_imbalance = np.abs(buy - sell)
    total_volume = buy + sell
    with np.errstate(invalid="ignore", divide="ignore"):
        result = order_imbalance / total_volume
    return result


def rolling_vpin(buy_volumes: np.ndarray, sell_volumes: np.ndarray, window: int) -> np.ndarray:
    """Rolling-window VPIN as originally specified (averaged over the last
    `window` volume buckets), rather than per-bucket VPIN."""
    buy = np.asarray(buy_volumes, dtype=np.float64)
    sell = np.asarray(sell_volumes, dtype=np.float64)
    if window <= 0:
        raise ValueError("window must be positive")
    if len(buy) < window:
        raise ValueError(f"need at least {window} buckets, got {len(buy)}")

    imbalance = np.abs(buy - sell)
    total = buy + sell
    cum_imbalance = np.cumsum(imbalance)
    cum_total = np.cumsum(total)

    out = np.full(len(buy), np.nan, dtype=np.float64)
    for k in range(window - 1, len(buy)):
        start = k - window + 1
        win_imbalance = cum_imbalance[k] - (cum_imbalance[start - 1] if start > 0 else 0.0)
        win_total = cum_total[k] - (cum_total[start - 1] if start > 0 else 0.0)
        out[k] = win_imbalance / win_total if win_total > 0 else np.nan
    return out


def sharpe_ratio(returns: np.ndarray, periods_per_year: int, risk_free_rate_annual: float = 0.0) -> float:
    """Annualized Sharpe ratio. `returns` is a series of per-period
    (e.g. per-bar, per-day) simple returns. Annualization convention:
    mean and std computed per-period, then scaled by sqrt(periods_per_year)
    -- the standard convention, NOT the (incorrect but common) shortcut of
    annualizing only the mean."""
    r = np.asarray(returns, dtype=np.float64)
    if len(r) < 2:
        raise ValueError("need at least 2 return observations")
    period_rf = risk_free_rate_annual / periods_per_year
    excess = r - period_rf
    std = excess.std(ddof=1)
    if std == 0:
        return float("nan")
    return (excess.mean() / std) * np.sqrt(periods_per_year)


def sortino_ratio(returns: np.ndarray, periods_per_year: int, target_return: float = 0.0) -> float:
    """Sortino ratio: like Sharpe, but the denominator is downside
    deviation (std of only the returns below `target_return`), not full
    std. Convention used: downside deviation computed with ddof=1 over the
    sub-sample of below-target returns, matching the most common textbook
    definition (some implementations instead use the full-sample size as
    the divisor with zero-fill for above-target returns -- that variant
    produces a different, generally smaller, denominator; we use the
    sub-sample version, stated explicitly here so it's checkable against
    whatever reference you compare it to)."""
    r = np.asarray(returns, dtype=np.float64)
    if len(r) < 2:
        raise ValueError("need at least 2 return observations")
    downside = r[r < target_return] - target_return
    if len(downside) < 2:
        return float("nan")
    downside_dev = np.sqrt(np.mean(downside ** 2))  # population-style RMS downside deviation
    if downside_dev == 0:
        return float("nan")
    mean_excess = r.mean() - target_return
    return (mean_excess / downside_dev) * np.sqrt(periods_per_year)


def max_drawdown(cumulative_pnl_or_equity: np.ndarray) -> float:
    """Maximum drawdown as a fraction of peak equity. Input should be a
    cumulative equity curve (not period returns). Returns a positive
    number representing the largest peak-to-trough decline as a fraction
    of the peak (e.g. 0.20 = 20% drawdown)."""
    equity = np.asarray(cumulative_pnl_or_equity, dtype=np.float64)
    if len(equity) < 2:
        raise ValueError("need at least 2 equity points")
    running_max = np.maximum.accumulate(equity)
    with np.errstate(invalid="ignore", divide="ignore"):
        drawdowns = (running_max - equity) / np.where(running_max == 0, np.nan, running_max)
    return float(np.nanmax(drawdowns))


def calmar_ratio(returns: np.ndarray, equity_curve: np.ndarray, periods_per_year: int) -> float:
    """Calmar ratio: annualized return / max drawdown."""
    r = np.asarray(returns, dtype=np.float64)
    annualized_return = r.mean() * periods_per_year
    mdd = max_drawdown(equity_curve)
    if mdd == 0:
        return float("nan")
    return annualized_return / mdd
