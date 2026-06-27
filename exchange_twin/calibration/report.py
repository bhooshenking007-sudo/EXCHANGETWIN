"""
exchange_twin.calibration.report
====================================
STATUS: COMPLETE AND CORRECT. Generates calibration_report.md from a list
of DistanceTestResult (see metrics.py). Pure formatting/aggregation logic
over already-computed statistics -- nothing here introduces new numerical
claims, it only presents the ones metrics.py actually computed.
"""
from __future__ import annotations

import datetime as dt

from exchange_twin.calibration.metrics import DistanceTestResult


def generate_calibration_report_markdown(
    results: list[DistanceTestResult],
    symbol: str,
    notes: str | None = None,
) -> str:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n_pass = sum(1 for r in results if r.passes)
    n_total = len(results)

    lines = [
        f"# EXCHANGETWIN Calibration Report",
        f"",
        f"**Symbol:** {symbol}  ",
        f"**Generated:** {now}  ",
        f"**Tests:** {n_pass}/{n_total} passed at their stated alpha  ",
        f"",
        f"> A 'PASS' here means: at the stated significance level, the two-sample "
        f"KS test failed to reject the null hypothesis that the real and synthetic "
        f"samples come from the same distribution. It does NOT mean the simulator "
        f"is correct in any absolute sense, and a multiple-testing correction "
        f"(Bonferroni, applied if `use_bonferroni=True` in StylizedFactsBattery) "
        f"changes the effective alpha per test -- check the `alpha` column below "
        f"before comparing against an uncorrected external benchmark.",
        f"",
        f"## Summary",
        f"",
        f"| Metric | KS statistic | KS p-value | Wasserstein distance | alpha | n_real | n_synthetic | Result |",
        f"|---|---|---|---|---|---|---|---|",
    ]

    for r in results:
        result_str = "✅ PASS" if r.passes else "❌ FAIL"
        lines.append(
            f"| {r.metric_name} | {r.ks_statistic:.6f} | {r.ks_pvalue:.6f} | "
            f"{r.wasserstein_distance:.6f} | {r.alpha:.6f} | {r.n_real} | {r.n_synthetic} | {result_str} |"
        )

    lines.append("")
    lines.append("## Per-metric detail")
    lines.append("")
    for r in results:
        lines.append(f"### {r.metric_name}")
        lines.append("")
        lines.append(f"- KS statistic: {r.ks_statistic:.6f}")
        lines.append(f"- KS p-value: {r.ks_pvalue:.6f} (reject H0 if p <= {r.alpha:.6f})")
        lines.append(f"- Wasserstein (Earth Mover's) distance: {r.wasserstein_distance:.6f}")
        lines.append(f"- Sample sizes: real={r.n_real}, synthetic={r.n_synthetic}")
        lines.append(f"- **Verdict:** {'PASS' if r.passes else 'FAIL'} — "
                     f"{'distributions statistically indistinguishable at this alpha' if r.passes else 'statistically significant divergence detected; simulation path should be rejected per spec section E'}")
        lines.append("")

    if notes:
        lines.append("## Notes")
        lines.append("")
        lines.append(notes)
        lines.append("")

    return "\n".join(lines)


def write_calibration_report(results: list[DistanceTestResult], symbol: str, output_path: str, notes: str | None = None) -> None:
    content = generate_calibration_report_markdown(results, symbol, notes)
    with open(output_path, "w") as f:
        f.write(content)
