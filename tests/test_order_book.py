"""
tests/test_order_book.py
Run with: python tests/test_order_book.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exchange_twin.data.reconstruction.order_book import OrderBook, BookCorruptedError
from exchange_twin.common.schema import Side


def test_load_snapshot_and_top_of_book():
    book = OrderBook("BTCUSDT")
    book.load_snapshot(
        bids=[(100.0, 1.0), (99.5, 2.0), (99.0, 3.0)],
        asks=[(100.5, 1.5), (101.0, 2.5)],
        last_update_id=1000,
    )
    bb, ba = book.top_of_book()
    assert bb == 100.0
    assert ba == 100.5
    assert book.last_update_id == 1000


def test_apply_diff_updates_level():
    book = OrderBook("BTCUSDT")
    book.load_snapshot(bids=[(100.0, 1.0)], asks=[(100.5, 1.0)], last_update_id=1)
    book.apply_diff(bid_updates=[(100.0, 5.0)], ask_updates=[], final_update_id=2)
    assert book.size_at(Side.BID, 100.0) == 5.0


def test_apply_diff_zero_qty_removes_level():
    book = OrderBook("BTCUSDT")
    book.load_snapshot(bids=[(100.0, 1.0), (99.0, 1.0)], asks=[(100.5, 1.0)], last_update_id=1)
    book.apply_diff(bid_updates=[(100.0, 0.0)], ask_updates=[], final_update_id=2)
    assert book.best_bid() == 99.0
    assert book.size_at(Side.BID, 100.0) == 0.0


def test_depth_ordering():
    book = OrderBook("BTCUSDT")
    book.load_snapshot(
        bids=[(99.0, 1.0), (100.0, 1.0), (99.5, 1.0)],
        asks=[(101.0, 1.0), (100.5, 1.0)],
        last_update_id=1,
    )
    bid_depth = book.depth(Side.BID, 3)
    assert [p for p, _ in bid_depth] == [100.0, 99.5, 99.0]  # best-first = descending
    ask_depth = book.depth(Side.ASK, 2)
    assert [p for p, _ in ask_depth] == [100.5, 101.0]  # best-first = ascending


def test_crossed_book_raises():
    book = OrderBook("BTCUSDT")
    try:
        book.load_snapshot(bids=[(101.0, 1.0)], asks=[(100.0, 1.0)], last_update_id=1)
        assert False, "expected BookCorruptedError"
    except BookCorruptedError:
        pass


def test_diff_creating_crossed_book_raises_on_validate():
    book = OrderBook("BTCUSDT")
    book.load_snapshot(bids=[(100.0, 1.0)], asks=[(101.0, 1.0)], last_update_id=1)
    # Inject a bid above the ask via diff -- this should NOT raise inside
    # apply_diff itself (by design, validation is decoupled from mutation
    # for throughput reasons) but MUST raise when validate_consistency runs.
    book.apply_diff(bid_updates=[(102.0, 1.0)], ask_updates=[], final_update_id=2)
    try:
        book.validate_consistency()
        assert False, "expected BookCorruptedError after crossing diff"
    except BookCorruptedError:
        pass


def test_volume_imbalance_sign():
    book = OrderBook("BTCUSDT")
    book.load_snapshot(
        bids=[(100.0, 10.0)],
        asks=[(100.5, 1.0)],
        last_update_id=1,
    )
    imb = book.volume_imbalance(depth_levels=5)
    assert imb is not None and imb > 0.5  # heavily bid-skewed


def test_one_sided_book_does_not_raise_but_flags_inconsistent():
    book = OrderBook("BTCUSDT")
    book.load_snapshot(bids=[(100.0, 1.0)], asks=[], last_update_id=1)
    result = book.validate_consistency()
    assert result.is_consistent is False
    assert "one-sided" in result.reasons[0]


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
