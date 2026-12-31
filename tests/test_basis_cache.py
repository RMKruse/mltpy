"""Tests for the Bernstein caches in mltpy.basis (#219).

Two stores hold assembled ``(B, dB)`` pairs:

* the global LRU, which serves prediction and is bounded by retained bytes
  (``_BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES``) and by entry count
  (``_BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE``);
* the per-call holder (a ``ContextVar``), which ``fit``, ``confint``,
  ``optimize`` and ``_optimize`` open, so that fits never read or write the
  global LRU and leave nothing behind.

Retained bytes are counted as ``B.nbytes + dB.nbytes + len(y_bytes)`` per
entry. The library keeps a running counter; these tests check it against an
independent sum over the entries (:func:`_retained`).
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator

import numpy as np
import pytest

import mltpy.basis as basis_mod
import mltpy.model as model_mod
import mltpy.optimizer as optimizer_mod
from mltpy import (
    ConditionalTransformationModel,
    InteractionBasis,
    OptimizerConfig,
    Polr,
    Survreg,
)
from mltpy.basis import BernsteinBasis, LogBernsteinBasis
from mltpy.optimizer import optimize
from mltpy.variables import CensoredData, CensoringType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_Key = tuple[int, tuple[float, float], bytes]
_Pair = tuple[np.ndarray, np.ndarray]


def _retained(cache: dict[_Key, _Pair]) -> int:
    """Independent payload sum: B, dB and the content key bytes per entry."""
    return sum(B.nbytes + dB.nbytes + len(key[2]) for key, (B, dB) in cache.items())


def _assert_invariants() -> None:
    """Counter equals the independent sum; both bounds hold."""
    cache = basis_mod._bernstein_assembled_cache
    counter = basis_mod._bernstein_assembled_cache_nbytes
    assert counter == _retained(cache)
    assert counter <= basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES
    assert len(cache) <= basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE


def _entry_bytes(n: int, k: int) -> int:
    """Payload of one entry: B and dB are (n, k+1) float64, the key 8n bytes."""
    return 8 * n * (2 * k + 3)


def make_basis(
    order: int = 4, support: tuple[float, float] = (0.0, 1.0)
) -> BernsteinBasis:
    return BernsteinBasis(order=order, support=support)


def _key(basis: BernsteinBasis, y: np.ndarray) -> _Key:
    return (
        basis.order,
        basis.support,
        np.ascontiguousarray(y, dtype=float).tobytes(),
    )


def _reference_pair(basis: BernsteinBasis, y: np.ndarray) -> _Pair:
    """The pre-#219 formulas, written out independently of the caches."""
    from scipy.special import comb

    k = basis.order
    a, b = basis.support
    t = (np.asarray(y, dtype=float) - a) / (b - a)

    def raw(deg: int) -> np.ndarray:
        i = np.arange(deg + 1, dtype=float)
        binom = comb(deg, i, exact=False)
        return binom * t[:, None] ** i * (1.0 - t[:, None]) ** (deg - i)

    B = raw(k)
    if k == 0:
        return B, np.zeros((len(t), 1))
    B_pad = np.pad(raw(k - 1), ((0, 0), (1, 1)))
    result = k * (B_pad[:, :-1] - B_pad[:, 1:])
    return B, result / (b - a)


def _reference_second_derivative(basis: BernsteinBasis, y: np.ndarray) -> np.ndarray:
    from scipy.special import comb

    k = basis.order
    a, b = basis.support
    t = (np.asarray(y, dtype=float) - a) / (b - a)
    if k <= 1:
        return np.zeros((len(t), k + 1))
    i = np.arange(k - 1, dtype=float)
    B_low = (
        comb(k - 2, i, exact=False)
        * t[:, None] ** i
        * (1.0 - t[:, None]) ** (k - 2 - i)
    )
    B_pad = np.pad(B_low, ((0, 0), (2, 2)))
    result = k * (k - 1) * (B_pad[:, :-2] - 2 * B_pad[:, 1:-1] + B_pad[:, 2:])
    return result / (b - a) ** 2


def _ys(count: int, n: int = 10) -> list[np.ndarray]:
    """``count`` distinct y vectors of equal length ``n`` inside [0, 1]."""
    return [np.linspace(0.0, 0.5 + 0.01 * i, n) for i in range(count)]


@pytest.fixture(autouse=True)
def _clean_cache() -> Iterator[None]:
    basis_mod._clear_bernstein_assembled_cache()
    yield
    basis_mod._clear_bernstein_assembled_cache()


@pytest.fixture
def small_budget(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    def set_budget(nbytes: int) -> None:
        monkeypatch.setattr(basis_mod, "_BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES", nbytes)

    return set_budget


# ---------------------------------------------------------------------------
# Raw cache removed
# ---------------------------------------------------------------------------


def test_raw_cache_is_gone() -> None:
    assert not hasattr(basis_mod, "_bernstein_cache")
    assert not hasattr(basis_mod, "_BERNSTEIN_CACHE_MAXSIZE")


def test_budget_constants() -> None:
    assert basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES == 64 * 2**20
    assert basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE == 32


# ---------------------------------------------------------------------------
# Byte-budgeted global LRU
# ---------------------------------------------------------------------------


class TestByteBudget:
    K = 3
    N = 10
    ENTRY = _entry_bytes(10, 3)  # 720 bytes

    def test_counter_matches_entry_formula(self) -> None:
        b = make_basis(self.K)
        b.evaluate_with_derivative(_ys(1, self.N)[0])
        assert basis_mod._bernstein_assembled_cache_nbytes == self.ENTRY
        _assert_invariants()

    def test_eviction_drops_oldest_until_within_budget(self, small_budget) -> None:
        small_budget(3 * self.ENTRY)
        b = make_basis(self.K)
        ys = _ys(5, self.N)
        for y in ys:
            b.evaluate_with_derivative(y)
            _assert_invariants()
        cache = basis_mod._bernstein_assembled_cache
        assert list(cache) == [_key(b, y) for y in ys[2:]]
        assert basis_mod._bernstein_assembled_cache_nbytes == 3 * self.ENTRY

    def test_one_large_insert_evicts_several(self, small_budget) -> None:
        small_budget(3 * self.ENTRY)
        b = make_basis(self.K)
        ys = _ys(3, self.N)
        for y in ys:
            b.evaluate_with_derivative(y)
        big = np.linspace(0.0, 0.9, 2 * self.N)  # 2 * ENTRY bytes
        b.evaluate_with_derivative(big)
        cache = basis_mod._bernstein_assembled_cache
        assert list(cache) == [_key(b, ys[2]), _key(b, big)]
        _assert_invariants()

    def test_entry_exactly_at_budget_is_stored(self, small_budget) -> None:
        small_budget(self.ENTRY)
        b = make_basis(self.K)
        y = _ys(1, self.N)[0]
        B, dB = b.evaluate_with_derivative(y)
        cache = basis_mod._bernstein_assembled_cache
        assert cache[_key(b, y)] == (B, dB)
        assert basis_mod._bernstein_assembled_cache_nbytes == self.ENTRY
        _assert_invariants()

    def test_oversize_refused_on_empty_cache(self, small_budget) -> None:
        small_budget(self.ENTRY - 1)
        b = make_basis(self.K)
        y = _ys(1, self.N)[0]
        B, dB = b.evaluate_with_derivative(y)
        B_ref, dB_ref = _reference_pair(b, y)
        np.testing.assert_array_equal(B, B_ref)
        np.testing.assert_array_equal(dB, dB_ref)
        assert not B.flags.writeable
        assert not dB.flags.writeable
        assert len(basis_mod._bernstein_assembled_cache) == 0
        assert basis_mod._bernstein_assembled_cache_nbytes == 0
        # Not stored: a repeat call builds afresh.
        B2, _ = b.evaluate_with_derivative(y.copy())
        assert B2 is not B
        np.testing.assert_array_equal(B2, B)

    def test_oversize_refused_leaves_cache_untouched(self, small_budget) -> None:
        small_budget(3 * self.ENTRY)
        b = make_basis(self.K)
        for y in _ys(2, self.N):
            b.evaluate_with_derivative(y)
        cache = basis_mod._bernstein_assembled_cache
        before = [(key, B, dB) for key, (B, dB) in cache.items()]
        counter = basis_mod._bernstein_assembled_cache_nbytes
        big = np.linspace(0.0, 1.0, 4 * self.N)  # 4 * ENTRY > budget
        B, dB = b.evaluate_with_derivative(big)
        np.testing.assert_array_equal(B, _reference_pair(b, big)[0])
        after = [(key, B_, dB_) for key, (B_, dB_) in cache.items()]
        assert len(after) == len(before)
        for (k0, B0, dB0), (k1, B1, dB1) in zip(before, after, strict=True):
            assert k0 == k1
            assert B0 is B1
            assert dB0 is dB1
        assert basis_mod._bernstein_assembled_cache_nbytes == counter
        _assert_invariants()

    def test_clear_resets_counter(self) -> None:
        b = make_basis(self.K)
        b.evaluate_with_derivative(_ys(1, self.N)[0])
        basis_mod._clear_bernstein_assembled_cache()
        assert len(basis_mod._bernstein_assembled_cache) == 0
        assert basis_mod._bernstein_assembled_cache_nbytes == 0


# ---------------------------------------------------------------------------
# Global LRU: hits, keys, entry-count limit, recency
# ---------------------------------------------------------------------------


class TestGlobalLRU:
    """The global LRU outside any fit (the per-call holder is tested below)."""

    def test_repeated_equal_content_y_returns_same_objects(self) -> None:
        """evaluate_with_derivative memoizes the assembled (B, dB) on y content:
        a fresh-but-equal array (the censored ``cd.exact[mask]`` slice pattern)
        hits the cache and returns the *identical* B and dB objects."""
        b = make_basis(order=4)
        y1 = np.linspace(0.1, 0.9, 20)
        y2 = y1.copy()  # distinct object, identical content
        assert y1 is not y2
        B1, dB1 = b.evaluate_with_derivative(y1)
        B2, dB2 = b.evaluate_with_derivative(y2)
        assert B2 is B1
        assert dB2 is dB1

    def test_evaluate_warms_shared_assembled_cache(self) -> None:
        """evaluate participates in the same assembled cache: calling it warms
        the (B, dB) entry so a subsequent evaluate_with_derivative is a full
        hit (no dB rebuild)."""
        from mltpy.basis import _bernstein_assembled_cache

        b = make_basis(order=4)
        y = np.linspace(0.1, 0.9, 18)
        key = (b.order, b.support, np.ascontiguousarray(y, dtype=float).tobytes())
        _bernstein_assembled_cache.pop(key, None)
        B_eval = b.evaluate(y)
        assert key in _bernstein_assembled_cache
        # And the warmed entry is what evaluate_with_derivative returns.
        B_pair, _ = b.evaluate_with_derivative(y.copy())
        assert B_pair is B_eval

    def test_evaluate_returns_read_only(self) -> None:
        b = make_basis(order=4)
        B = b.evaluate(np.linspace(0.0, 1.0, 10))
        assert not B.flags.writeable
        with pytest.raises(ValueError):
            B[0, 0] = 1.0

    def test_cache_is_bounded(self) -> None:
        """Distinct y across many fits cannot grow the cache without limit."""
        from mltpy.basis import _BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE as maxsize
        from mltpy.basis import _bernstein_assembled_cache as cache

        b = make_basis(order=3)
        for i in range(maxsize + 5):
            # Distinct length → distinct content, all within [0, 1].
            b.evaluate_with_derivative(np.linspace(0.0, 1.0, 10 + i))
        assert len(cache) == maxsize
        # The byte counter tracks the entries exactly (#219).
        retained = sum(B.nbytes + dB.nbytes + len(k[2]) for k, (B, dB) in cache.items())
        assert basis_mod._bernstein_assembled_cache_nbytes == retained
        assert retained <= basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES

    @pytest.mark.parametrize("trigger", ["count", "bytes"])
    def test_hit_refreshes_recency(self, trigger: str, small_budget) -> None:
        """A hit refreshes recency (move_to_end), so a recently touched old
        entry survives the next eviction, whether the entry count or the byte
        budget triggers it, and the next-oldest is dropped instead."""
        k, n = 3, 10
        if trigger == "count":
            capacity = basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE
        else:
            capacity = 3
            small_budget(capacity * _entry_bytes(n, k))
        b = make_basis(k)
        ys = _ys(capacity + 1, n)
        for y in ys[:capacity]:
            b.evaluate_with_derivative(y)
        b.evaluate_with_derivative(ys[0].copy())  # touch the oldest
        b.evaluate_with_derivative(ys[capacity])  # one eviction
        cache = basis_mod._bernstein_assembled_cache
        assert _key(b, ys[0]) in cache  # protected by the refresh
        assert _key(b, ys[1]) not in cache  # evicted instead
        assert len(cache) == capacity
        if trigger == "count":  # the byte budget never binds
            assert 2 * _retained(cache) < basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES
        else:  # the entry count never binds
            assert capacity < basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE
        _assert_invariants()

    def test_keys_distinguish_content_order_support(self) -> None:
        """No false hits: differing y content, order, or support never collide."""
        y = np.linspace(0.1, 0.9, 12)
        # Different content → different cached object.
        b = make_basis(order=4)
        B1, _ = b.evaluate_with_derivative(y)
        B2, _ = b.evaluate_with_derivative(np.linspace(0.1, 0.9, 13))
        assert B1 is not B2
        # Different order at equal y/support → distinct shapes, no collision.
        b5 = BernsteinBasis(order=5, support=(0.0, 1.0))
        B5, _ = b5.evaluate_with_derivative(y.copy())
        assert B1.shape[1] == 5 and B5.shape[1] == 6
        # Different support at equal y/order → distinct normalisation & scale.
        b_wide = BernsteinBasis(order=4, support=(-1.0, 2.0))
        _, dB_unit = b.evaluate_with_derivative(y.copy())
        _, dB_wide = b_wide.evaluate_with_derivative(y.copy())
        assert not np.allclose(dB_unit, dB_wide)


def test_changing_batch_prediction_stays_within_real_budget() -> None:
    """32 different 10^5-row CDF batches at order 6 retained 561.52 MiB before
    #219; with the 64 MiB budget the cache keeps only the newest batches."""
    rng = np.random.default_rng(219)
    model = ConditionalTransformationModel(
        basis=BernsteinBasis(order=6, support=(0.0, 1.0)),
        optimizer_config=OptimizerConfig(random_state=0),
    ).fit(rng.uniform(0.05, 0.95, 200))
    basis_mod._clear_bernstein_assembled_cache()
    n, batches = 100_000, 32
    entry = _entry_bytes(n, 6)
    assert batches * entry > basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES
    last = None
    for i in range(batches):
        last = np.linspace(0.0, 1.0 - 1e-3 * i, n)
        model.predict(last, what="distribution")
        _assert_invariants()
    cache = basis_mod._bernstein_assembled_cache
    assert len(cache) == basis_mod._BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES // entry
    assert _key(model.basis, last) in cache


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------


def test_threaded_use_holds_the_bounds(small_budget) -> None:
    k = 4
    entry = _entry_bytes(50, k)
    small_budget(5 * entry)
    b = make_basis(k)
    shared = [np.linspace(0.0, 0.6 + 0.01 * i, 50) for i in range(4)]
    n_threads = 8
    own = [
        [np.linspace(0.05 * t, 0.9, 50 + j) for j in range(6)] for t in range(n_threads)
    ]
    expected = {id(y): _reference_pair(b, y) for ys in [shared, *own] for y in ys}
    start = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def work(t: int) -> None:
        try:
            start.wait(timeout=30)
            for _ in range(20):
                for y in [*shared, *own[t]]:
                    B, dB = b.evaluate_with_derivative(y)
                    B_ref, dB_ref = expected[id(y)]
                    if not (np.array_equal(B, B_ref) and np.array_equal(dB, dB_ref)):
                        raise AssertionError("cached pair differs from a fresh build")
        except BaseException as exc:  # noqa: BLE001 - reported to the main thread
            errors.append(exc)

    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=work, args=(t,)) for t in range(n_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
    finally:
        sys.setswitchinterval(old_interval)
    assert not errors, errors
    _assert_invariants()


def test_double_miss_counts_bytes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two threads miss the same key and both build before either inserts:
    the second insert returns the stored pair and discards its own."""
    barrier = threading.Barrier(2)
    real_build = basis_mod._bernstein_matrix_uncached

    def synchronised_build(t: np.ndarray, k: int) -> np.ndarray:
        barrier.wait(timeout=30)
        return real_build(t, k)

    monkeypatch.setattr(basis_mod, "_bernstein_matrix_uncached", synchronised_build)
    b = make_basis(4)
    y = np.linspace(0.0, 1.0, 25)
    results: list[_Pair] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            results.append(b.evaluate_with_derivative(y.copy()))
        except BaseException as exc:  # noqa: BLE001 - reported to the main thread
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors, errors
    assert len(results) == 2
    assert results[0][0] is results[1][0]
    assert results[0][1] is results[1][1]
    assert len(basis_mod._bernstein_assembled_cache) == 1
    assert basis_mod._bernstein_assembled_cache_nbytes == _entry_bytes(25, 4)
    _assert_invariants()


# ---------------------------------------------------------------------------
# derivative()
# ---------------------------------------------------------------------------

_SUPPORTS = [(0.0, 1.0), (-2.0, 3.5), (1e-3, 7.0)]


@pytest.mark.parametrize("order", [0, 1, 6, 20])
@pytest.mark.parametrize("support", _SUPPORTS)
def test_first_derivative_bitwise_equal_to_old_formula(order, support) -> None:
    b = BernsteinBasis(order=order, support=support)
    a, c = support
    y = np.concatenate([[a], np.linspace(a, c, 37)[1:-1], [c]])
    dB = b.derivative(y, order=1)
    np.testing.assert_array_equal(dB, _reference_pair(b, y)[1])


@pytest.mark.parametrize("order", [0, 1, 6, 20])
def test_first_derivative_is_read_only(order) -> None:
    b = make_basis(order)
    dB = b.derivative(np.linspace(0.0, 1.0, 9), order=1)
    assert not dB.flags.writeable
    with pytest.raises(ValueError):
        dB[0, 0] = 1.0


def test_first_derivative_is_the_assembled_entry() -> None:
    b = make_basis(5)
    y = np.linspace(0.0, 1.0, 11)
    _, dB = b.evaluate_with_derivative(y)
    assert b.derivative(y.copy(), order=1) is dB


@pytest.mark.parametrize("order", [0, 1, 2, 6, 20])
@pytest.mark.parametrize("support", _SUPPORTS)
def test_second_derivative_unchanged_and_uncached(order, support) -> None:
    b = BernsteinBasis(order=order, support=support)
    y = np.linspace(*support, 23)
    d2 = b.derivative(y, order=2)
    np.testing.assert_array_equal(d2, _reference_second_derivative(b, y))
    assert len(basis_mod._bernstein_assembled_cache) == 0
    assert basis_mod._bernstein_assembled_cache_nbytes == 0


def test_log_bernstein_derivative_unchanged() -> None:
    lb = LogBernsteinBasis(order=5, support=(0.5, 8.0))
    y = np.linspace(0.5, 8.0, 31)
    inner = BernsteinBasis(order=5, support=(np.log(0.5), np.log(8.0)))
    expected = _reference_pair(inner, np.log(y))[1] / y[:, None]
    np.testing.assert_array_equal(lb.derivative(y, order=1), expected)


def test_derivative_errors_unchanged() -> None:
    b = make_basis(3)
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        b.derivative(np.array([0.5]), order=3)
    with pytest.raises(ValueError, match="outside support"):
        b.derivative(np.array([1.5]), order=1)


# ---------------------------------------------------------------------------
# Per-call holder
# ---------------------------------------------------------------------------


def _holder() -> object:
    return basis_mod._bernstein_fit_holder.get()


def _assert_nothing_left() -> None:
    assert _holder() is None
    assert len(basis_mod._bernstein_assembled_cache) == 0
    assert basis_mod._bernstein_assembled_cache_nbytes == 0


def test_holder_reads_and_writes_only_the_holder() -> None:
    b = make_basis(4)
    y = np.linspace(0.0, 1.0, 13)
    with basis_mod._bernstein_design_holder():
        held = _holder()
        assert isinstance(held, dict)
        B, dB = b.evaluate_with_derivative(y)
        assert not B.flags.writeable
        assert not dB.flags.writeable
        B2, dB2 = b.evaluate_with_derivative(y.copy())
        assert B2 is B and dB2 is dB
        assert b.derivative(y, order=1) is dB
        assert len(held) == 1
        assert len(basis_mod._bernstein_assembled_cache) == 0
    _assert_nothing_left()


def test_holder_ignores_the_global_entry() -> None:
    """A global entry is not read inside a lifetime; held entries are equal."""
    b = make_basis(4)
    y = np.linspace(0.0, 1.0, 13)
    B_global, _ = b.evaluate_with_derivative(y)
    with basis_mod._bernstein_design_holder():
        B_held, _ = b.evaluate_with_derivative(y)
    assert B_held is not B_global
    np.testing.assert_array_equal(B_held, B_global)


def test_nested_holders_share_the_outer_one() -> None:
    with basis_mod._bernstein_design_holder():
        outer = _holder()
        with basis_mod._bernstein_design_holder():
            assert _holder() is outer
        assert _holder() is outer
    assert _holder() is None


def test_holder_dropped_on_exception() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with basis_mod._bernstein_design_holder():
            make_basis(3).evaluate(np.linspace(0.0, 1.0, 5))
            raise RuntimeError("boom")
    _assert_nothing_left()


def _rng() -> np.random.Generator:
    return np.random.default_rng(2190)


def _fit_exact() -> ConditionalTransformationModel:
    rng = _rng()
    return ConditionalTransformationModel(
        basis=BernsteinBasis(order=5, support=(0.0, 1.0)),
        optimizer_config=OptimizerConfig(random_state=0),
    ).fit(rng.uniform(0.05, 0.95, 120), X=rng.normal(size=(120, 1)))


def _fit_right_censored() -> ConditionalTransformationModel:
    rng = _rng()
    y = rng.uniform(0.05, 0.95, 120)
    cd = CensoredData.right_censored(y, rng.uniform(size=120) < 0.3)
    return ConditionalTransformationModel(
        basis=BernsteinBasis(order=4, support=(0.0, 1.0)),
        censoring=CensoringType.RIGHT,
        optimizer_config=OptimizerConfig(random_state=0),
    ).fit(cd)


def _fit_interaction() -> ConditionalTransformationModel:
    rng = _rng()
    return ConditionalTransformationModel(
        basis=InteractionBasis(
            BernsteinBasis(order=3, support=(0.0, 1.0)),
            BernsteinBasis(order=1, support=(0.0, 1.0)),
        ),
        optimizer_config=OptimizerConfig(random_state=0),
    ).fit(rng.uniform(0.05, 0.95, 120), X=rng.uniform(size=(120, 1)))


def _fit_survreg() -> Survreg:
    rng = _rng()
    y = rng.uniform(0.6, 7.5, 120)
    cd = CensoredData.right_censored(y, rng.uniform(size=120) < 0.2)
    model = Survreg(
        support=(0.5, 8.0),
        order=4,
        optimizer_config=OptimizerConfig(random_state=0),
    )
    return model.fit(cd)


def _fit_polr() -> Polr:
    rng = _rng()
    X = rng.normal(size=(150, 1))
    levels = np.digitize(X[:, 0] + rng.normal(size=150), [-0.5, 0.5])
    return Polr(optimizer_config=OptimizerConfig(random_state=0)).fit(levels, X)


@pytest.mark.parametrize(
    "fit",
    [_fit_exact, _fit_right_censored, _fit_interaction, _fit_survreg, _fit_polr],
    ids=["exact", "right", "interaction", "survreg", "polr"],
)
def test_fit_leaves_nothing_behind(fit) -> None:
    fit()
    _assert_nothing_left()


def test_profile_confint_leaves_nothing_behind() -> None:
    model = _fit_exact()
    model.confint(parm=[0], type="profile")
    _assert_nothing_left()


def test_direct_optimize_leaves_nothing_behind() -> None:
    rng = _rng()
    optimize(
        BernsteinBasis(order=4, support=(0.0, 1.0)),
        rng.uniform(0.05, 0.95, 80),
        config=OptimizerConfig(random_state=0),
    )
    _assert_nothing_left()


def test_exception_mid_fit_drops_the_holder(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_optimize(basis, y, *args, **kwargs):
        assert _holder() is not None
        basis.evaluate_with_derivative(y)
        raise RuntimeError("solver exploded")

    monkeypatch.setattr(model_mod, "optimize", failing_optimize)
    with pytest.raises(RuntimeError, match="solver exploded"):
        ConditionalTransformationModel(
            basis=BernsteinBasis(order=3, support=(0.0, 1.0)),
        ).fit(np.linspace(0.1, 0.9, 30))
    _assert_nothing_left()


def test_one_holder_per_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """fit → optimize → _optimize and the eager Hessian/estfun all see the
    holder that fit opened."""
    seen: list[object] = []
    real = BernsteinBasis.evaluate_with_derivative

    def spy(self: BernsteinBasis, y: np.ndarray) -> _Pair:
        seen.append(_holder())
        return real(self, y)

    monkeypatch.setattr(BernsteinBasis, "evaluate_with_derivative", spy)
    _fit_exact()
    assert seen
    assert seen[0] is not None
    assert all(h is seen[0] for h in seen)


def test_polr_fit_uses_one_holder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Polr.fit → ConditionalTransformationModel.fit (owner) → optimize →
    _optimize: the inner calls reuse the outer holder."""
    seen: list[object] = []
    real_optimize = model_mod.optimize
    real_inner = optimizer_mod._optimize

    def spy_optimize(*args, **kwargs):
        seen.append(_holder())
        return real_optimize(*args, **kwargs)

    def spy_inner(*args, **kwargs):
        seen.append(_holder())
        return real_inner(*args, **kwargs)

    monkeypatch.setattr(model_mod, "optimize", spy_optimize)
    monkeypatch.setattr(optimizer_mod, "_optimize", spy_inner)
    _fit_polr()
    assert len(seen) >= 2
    assert seen[0] is not None
    assert all(h is seen[0] for h in seen)
    _assert_nothing_left()


def test_score_after_fit_uses_the_global_cache() -> None:
    rng = _rng()
    y = rng.uniform(0.05, 0.95, 120)
    model = ConditionalTransformationModel(
        basis=BernsteinBasis(order=5, support=(0.0, 1.0)),
        optimizer_config=OptimizerConfig(random_state=0),
    ).fit(y)
    _assert_nothing_left()
    model.score(y)
    assert _key(model.basis, y) in basis_mod._bernstein_assembled_cache
    _assert_invariants()


class _HolderOff:
    """Stand-in for the ContextVar that never holds: fits use the global LRU."""

    def get(self) -> None:
        return None

    def set(self, value: object) -> None:
        return None

    def reset(self, token: object) -> None:
        return None


def _fit_and_profile() -> tuple[np.ndarray, float, np.ndarray]:
    model = _fit_exact()
    ci = model.confint(parm=[0, 6], type="profile")
    return model.theta_.copy(), float(model.result_.log_likelihood), ci


def test_oversize_design_fit_is_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a 1 KiB budget every training design is oversize. The holder fit
    must equal, bit for bit, a fit served by the global LRU at the real budget,
    and must leave the global cache empty."""
    monkeypatch.setattr(basis_mod, "_BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES", 1024)
    theta_held, nll_held, ci_held = _fit_and_profile()
    _assert_nothing_left()

    monkeypatch.undo()
    monkeypatch.setattr(basis_mod, "_bernstein_fit_holder", _HolderOff())
    basis_mod._clear_bernstein_assembled_cache()
    theta_global, nll_global, ci_global = _fit_and_profile()
    assert len(basis_mod._bernstein_assembled_cache) > 0  # served globally

    np.testing.assert_array_equal(theta_held, theta_global)
    assert nll_held == nll_global
    np.testing.assert_array_equal(ci_held, ci_global)
