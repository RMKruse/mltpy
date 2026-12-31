"""The interaction design as the interaction path's likelihood evaluator (#327).

``_InteractionDesign`` follows the censored design's precedent (#300): built
once from ``(basis, y, X, weights, offset, scaling)``, validated at build,
with the positive-weight rows cut once, and evaluated through
``(θ, dist)`` methods. ``reweighted`` gives the design of the solver weights.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any  # heterogeneous case records

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import mltpy.likelihood as likelihood
import mltpy.optimizer as opt
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import (
    _LAPLACE_SMOOTH_OPS,
    DistOps,
    InfeasibleParameterError,
    _exact_logpdf,
    _get_dist,
    _InteractionDesign,
    _negative_log_likelihood_from_dist,
    hessian,
    log_likelihood,
    negative_log_likelihood,
    score_matrix,
)
from mltpy.optimizer import OptimizerConfig, _solver_weights, optimize
from mltpy.variables import CensoredData, CensoringType

N = 40
DISTS = [
    "normal",
    "logistic",
    "min_extreme_value",
    "max_extreme_value",
    "exponential",
    "laplace",
    "cauchy",
    "laplace_smooth",
]
WEIGHTINGS = ["none", "positive", "zero"]
VARIANTS = [
    (w, offset, scaling)
    for w, offset, scaling in itertools.product(
        WEIGHTINGS, [False, True], [False, True]
    )
]


def _ops(name: str) -> DistOps:
    return _LAPLACE_SMOOTH_OPS if name == "laplace_smooth" else _get_dist(name)


def _case(
    weighting: str = "zero",
    *,
    offset: bool = True,
    scaling: bool = False,
    positive_h: bool = False,
) -> dict[str, Any]:
    """A stratified design whose θ is strictly monotone in every column.

    ``positive_h`` lifts every column by 2.5, so that ``h > 0`` on every row
    (the exponential base's support); the x-basis is a partition of unity.
    """
    rng = np.random.default_rng(11)
    y = np.sort(rng.uniform(0.05, 0.95, N))
    X = rng.normal(size=(N, 1))
    xs = rng.normal(size=(N, 1))
    weights: np.ndarray | None = None
    if weighting != "none":
        weights = rng.integers(1, 4, N).astype(np.float64)
        if weighting == "zero":
            weights[::7] = 0.0
    Theta = np.c_[np.linspace(-1.2, 1.4, 4), np.linspace(-0.9, 1.9, 4)]
    if positive_h:
        Theta = Theta + 2.5
    theta = Theta.ravel()
    if scaling:
        theta = np.r_[theta, -0.25]
    return {
        "basis": InteractionBasis(
            BernsteinBasis(3, (0.0, 1.0)), BernsteinBasis(1, (-4.0, 4.0))
        ),
        "y": y,
        "X": X,
        "weights": weights,
        "offset": rng.normal(scale=0.1, size=N) if offset else None,
        "scaling": xs if scaling else None,
        "theta": theta,
    }


def _build(case: dict[str, Any]) -> _InteractionDesign:
    return _InteractionDesign.build(
        case["basis"],
        case["y"],
        case["X"],
        case["weights"],
        case["offset"],
        case["scaling"],
    )


def _counting_calls(
    monkeypatch: pytest.MonkeyPatch, owner: Any, name: str
) -> Callable[[], int]:
    calls = [0]
    original = getattr(owner, name)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapped)
    return lambda: calls[0]


def _row_slices(design: _InteractionDesign) -> tuple[Any, ...]:
    return (
        design.design,
        design.d_design,
        design.row_offset,
        design.row_scaling,
    )


# ---------------------------------------------------------------------------
# Score rows are the gradient's terms
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:scaling= with InteractionBasis:UserWarning")
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize(("weighting", "offset", "scaling"), VARIANTS)
def test_gradient_is_minus_the_sum_of_the_score_rows(
    weighting: str, offset: bool, scaling: bool, dist: str
) -> None:
    """Row ``i`` is ``w_i · ∂ℓ_i/∂θ``, so ``∂(−ℓ)/∂θ = −Σ_i`` of them, under
    every base and the Laplace smooth part."""
    case = _case(
        weighting, offset=offset, scaling=scaling, positive_h=dist == "exponential"
    )
    design = _build(case)
    ops = _ops(dist)
    _, grad = design.nll_and_grad(case["theta"], ops)
    rows = design.score_rows(case["theta"], ops)
    assert rows.shape == (N, len(case["theta"]))
    if case["weights"] is not None:
        zero = case["weights"] == 0
        assert_array_equal(rows[zero], 0.0)
    assert_allclose(-rows.sum(axis=0), grad, rtol=1e-12)


def test_score_rows_take_the_gradient_kernel_on_the_laplace_kink() -> None:
    """An exact row at ``h = 0`` scores 0 (``sign(0)``) under the smooth part."""
    case = _case("none", offset=False)
    design = _build(case)
    # Put the first row on the kink: offset its h to exactly zero.
    h = design.design @ case["theta"]
    on_kink = {**case, "offset": np.r_[-h[0], np.zeros(N - 1)]}
    design = _build(on_kink)
    for ops in (_get_dist("laplace"), _LAPLACE_SMOOTH_OPS):
        _, grad = design.nll_and_grad(case["theta"], ops)
        rows = design.score_rows(case["theta"], ops)
        assert_allclose(-rows.sum(axis=0), grad, rtol=1e-12)


# ---------------------------------------------------------------------------
# Each method keeps its summation (amendment A)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_value_paths_keep_their_summations(weighting: str) -> None:
    """Unweighted, ``nll`` sums per row and ``nll_and_grad`` adds two sums;
    weighted, both take one dot product. Bit for bit."""
    case = _case(weighting)
    design = _build(case)
    ops = _get_dist("logistic")
    keep = slice(None) if case["weights"] is None else case["weights"] > 0
    A, D = case["basis"].evaluate_with_derivative(case["y"][keep], case["X"][keep])
    h = A @ case["theta"] + case["offset"][keep]
    hp = D @ case["theta"]
    log_pdf = _exact_logpdf(h, ops)
    if case["weights"] is None:
        per_row = -float(np.sum(log_pdf + np.log(hp)))
        two_sums = -float(np.sum(log_pdf) + np.sum(np.log(hp)))
    else:
        w = case["weights"][keep]
        per_row = two_sums = -float(np.dot(w, log_pdf + np.log(hp)))
    assert design.nll(case["theta"], ops) == per_row
    assert design.log_likelihood(case["theta"], ops) == -per_row
    assert design.nll_and_grad(case["theta"], ops)[0] == two_sums


# ---------------------------------------------------------------------------
# Built once: positive rows cut and inputs validated at build
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_build_cuts_the_positive_weight_rows_once(weighting: str) -> None:
    case = _case(weighting, scaling=True)
    design = _build(case)
    keep = np.ones(N, bool) if case["weights"] is None else case["weights"] > 0
    m = int(keep.sum())
    assert design.n == N
    assert design.design.shape == design.d_design.shape == (m, 8)
    assert design.row_offset is not None and design.row_offset.shape == (m,)
    assert design.row_scaling is not None and design.row_scaling.shape == (m, 1)
    A, D = case["basis"].evaluate_with_derivative(case["y"][keep], case["X"][keep])
    assert_array_equal(design.design, A)
    assert_array_equal(design.d_design, D)


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_build_always_validates(
    monkeypatch: pytest.MonkeyPatch, weighting: str
) -> None:
    """Validation runs once, at build, whatever the weights; no evaluation
    and no shared reweighting repeats it."""
    validations = _counting_calls(monkeypatch, likelihood, "_validate_likelihood_input")
    case = _case(weighting, scaling=True)
    design = _build(case)
    assert validations() == 1
    obj_weights, _ = _solver_weights(case["weights"], N)
    for d in (design, design.reweighted(obj_weights)):
        for dist in DISTS:
            ops = _ops(dist)
            theta = _case(weighting, scaling=True, positive_h=dist == "exponential")[
                "theta"
            ]
            d.log_likelihood(theta, ops)
            d.nll(theta, ops)
            d.nll_and_grad(theta, ops)
            d.hessian(theta, ops)
            d.score_rows(theta, ops)
    assert validations() == 1


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_a_fit_validates_once(monkeypatch: pytest.MonkeyPatch, weighting: str) -> None:
    validations = _counting_calls(monkeypatch, likelihood, "_validate_likelihood_input")
    case = _case(weighting)
    optimize(
        case["basis"],
        case["y"],
        X=case["X"],
        weights=case["weights"],
        offset=case["offset"],
        config=OptimizerConfig(random_state=0),
    )
    assert validations() == 1


@pytest.mark.parametrize(
    ("built", "used"),
    [("none", "none"), ("none", "array"), ("array", "none"), ("zero", "zero")],
)
def test_reweighting_shares_the_positive_rows(built: str, used: str) -> None:
    """With the same positive rows only the weights are re-sliced."""
    case = _case("positive" if built == "array" else built, scaling=True)
    design = _build(case)
    if used == "none":
        target = None
    elif used == "array":
        target = np.random.default_rng(3).uniform(0.5, 2.0, N)
    else:
        target, _ = _solver_weights(case["weights"], N)
    reweighted = design.reweighted(target)
    shared = zip(_row_slices(reweighted), _row_slices(design), strict=True)
    assert all(a is b for a, b in shared)
    fresh = _build({**case, "weights": target})
    ops = _get_dist("normal")
    theta = case["theta"]
    assert reweighted.nll(theta, ops) == fresh.nll(theta, ops)
    assert_array_equal(
        reweighted.nll_and_grad(theta, ops)[1], fresh.nll_and_grad(theta, ops)[1]
    )
    assert_array_equal(reweighted.hessian(theta, ops), fresh.hessian(theta, ops))
    assert_array_equal(reweighted.score_rows(theta, ops), fresh.score_rows(theta, ops))


def test_reweighting_rebuilds_where_rescaling_zeroes_a_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subnormal weight divided by the weight sum rounds to zero."""
    case = _case("positive")
    case["weights"][0] = 5e-324
    obj_weights, _ = _solver_weights(case["weights"], N)
    assert obj_weights[0] == 0.0
    design = _build(case)
    validations = _counting_calls(monkeypatch, likelihood, "_validate_likelihood_input")
    reweighted = design.reweighted(obj_weights)
    assert validations() == 1
    assert reweighted.design.shape[0] == N - 1
    fresh = _build({**case, "weights": obj_weights})
    ops = _get_dist("normal")
    assert reweighted.nll(case["theta"], ops) == fresh.nll(case["theta"], ops)


# ---------------------------------------------------------------------------
# Errors: build refuses what the adapters refused; a missing X keeps its own
# ---------------------------------------------------------------------------


def _censored(case: dict[str, Any]) -> None:
    case["y"] = CensoredData.right_censored(case["y"], np.arange(N) % 3 == 0)


def _truncated(case: dict[str, Any]) -> None:
    y = case["y"]
    case["y"] = CensoredData(
        exact=y.copy(), lower=y.copy(), upper=y.copy(), trunc_lower=0.5 * y
    )


def _zero_row_off_support(case: dict[str, Any]) -> None:
    case["y"] = np.r_[1.5, case["y"][1:]]
    case["weights"][0] = 0.0


def _zero_row_bad_x(case: dict[str, Any]) -> None:
    case["X"] = np.r_[[[np.nan]], case["X"][1:]]
    case["weights"][0] = 0.0


# The messages the interaction adapters raised before #327 (at b08c833).
@pytest.mark.parametrize(
    ("mutate", "error", "message"),
    [
        (
            _censored,
            NotImplementedError,
            "InteractionBasis supports exact data only; got 14 censored row(s).",
        ),
        (
            _truncated,
            NotImplementedError,
            "InteractionBasis does not support truncation; got CensoredData with "
            "truncation bounds.",
        ),
        (
            _zero_row_off_support,
            ValueError,
            "y must lie within basis support [0.0, 1.0]; got 1.5 on a zero-weight row.",
        ),
        (
            _zero_row_bad_x,
            ValueError,
            "X must be finite; got nan on a zero-weight row.",
        ),
    ],
    ids=["censored", "truncated", "zero-row-off-support", "zero-row-bad-x"],
)
def test_build_refuses_what_the_adapters_refused(
    mutate: Callable[[dict[str, Any]], None], error: type[Exception], message: str
) -> None:
    """``build`` raises the adapters' pre-#327 errors, word for word, and the
    adapters (which now build a design) still raise them."""
    case = _case("positive")
    mutate(case)
    with pytest.raises(error) as from_build:
        _build(case)
    assert str(from_build.value) == message
    with pytest.raises(error) as from_adapter:
        _negative_log_likelihood_from_dist(
            case["theta"],
            case["basis"],
            case["y"],
            case["X"],
            CensoringType.RIGHT
            if isinstance(case["y"], CensoredData)
            else CensoringType.NONE,
            True,
            _get_dist("normal"),
            weights=case["weights"],
        )
    assert str(from_adapter.value) == message


def test_an_interaction_fit_evaluates_its_rows_before_the_option_checks() -> None:
    """The fit's design is built in ``_optimize_held`` (#327), where the
    shift design is, and evaluates its positive-weight rows at build: an
    off-support response is refused before an invalid option. Before #327
    the rows were evaluated in the problem, after the option checks; the
    shift design evaluates none at build, so its option checks come first."""
    case = _case("none")
    y = np.r_[2.0, case["y"][1:]]
    with pytest.raises(ValueError, match="outside support"):
        optimize(case["basis"], y, X=case["X"], config=OptimizerConfig(search_budget=0))


_PUBLIC_MISSING_X = {
    "log_likelihood": (
        lambda c: log_likelihood(c["theta"], c["basis"], c["y"], weights=c["weights"]),
        "InteractionBasis requires X to be provided for likelihood evaluation.",
    ),
    "negative_log_likelihood": (
        lambda c: negative_log_likelihood(
            c["theta"], c["basis"], c["y"], gradient=True, weights=c["weights"]
        ),
        "InteractionBasis requires X to be provided for likelihood evaluation.",
    ),
    "hessian": (
        lambda c: hessian(c["theta"], c["basis"], c["y"], weights=c["weights"]),
        "InteractionBasis requires X for hessian computation.",
    ),
    "score_matrix": (
        lambda c: score_matrix(c["theta"], c["basis"], c["y"], weights=c["weights"]),
        "InteractionBasis requires X for score_matrix computation.",
    ),
    "fit": (
        lambda c: optimize(c["basis"], c["y"], weights=c["weights"]),
        "InteractionBasis.fit() requires X (covariate matrix). "
        "Pass the stratum labels as X.",
    ),
}


@pytest.mark.parametrize("weighting", ["none", "zero"])
@pytest.mark.parametrize("entry", sorted(_PUBLIC_MISSING_X))
def test_a_missing_x_keeps_its_message(entry: str, weighting: str) -> None:
    call, message = _PUBLIC_MISSING_X[entry]
    with pytest.raises(ValueError) as raised:
        call(_case(weighting))
    assert str(raised.value) == message


@pytest.mark.parametrize("entry", sorted(_PUBLIC_MISSING_X))
def test_a_missing_x_comes_after_the_input_checks(entry: str) -> None:
    """Censored rows are refused first, as before #327."""
    call, _ = _PUBLIC_MISSING_X[entry]
    case = _case("none")
    _censored(case)
    with pytest.raises(NotImplementedError, match="supports exact data only"):
        call(case)


# ---------------------------------------------------------------------------
# The public adapters build one design per call; no free kernel remains
# ---------------------------------------------------------------------------


_PUBLIC = {
    "log_likelihood": lambda c, ops: (
        log_likelihood(c["theta"], c["basis"], c["y"], c["X"], **_kw(c)),
        lambda d: d.log_likelihood(c["theta"], ops),
    ),
    "negative_log_likelihood": lambda c, ops: (
        negative_log_likelihood(c["theta"], c["basis"], c["y"], c["X"], **_kw(c)),
        lambda d: d.nll(c["theta"], ops),
    ),
    "negative_log_likelihood_gradient": lambda c, ops: (
        negative_log_likelihood(
            c["theta"], c["basis"], c["y"], c["X"], gradient=True, **_kw(c)
        )[1],
        lambda d: d.nll_and_grad(c["theta"], ops)[1],
    ),
    "hessian": lambda c, ops: (
        hessian(c["theta"], c["basis"], c["y"], c["X"], **_kw(c)),
        lambda d: d.hessian(c["theta"], ops),
    ),
    "score_matrix": lambda c, ops: (
        score_matrix(c["theta"], c["basis"], c["y"], c["X"], **_kw(c)),
        lambda d: d.score_rows(c["theta"], ops),
    ),
}


def _kw(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "base_distribution": "logistic",
        "weights": case["weights"],
        "offset": case["offset"],
        "scaling": case["scaling"],
    }


@pytest.mark.filterwarnings("ignore:scaling= with InteractionBasis:UserWarning")
@pytest.mark.parametrize(("weighting", "offset", "scaling"), VARIANTS)
@pytest.mark.parametrize("public", sorted(_PUBLIC))
def test_the_public_adapters_build_one_design(
    monkeypatch: pytest.MonkeyPatch,
    public: str,
    weighting: str,
    offset: bool,
    scaling: bool,
) -> None:
    case = _case(weighting, offset=offset, scaling=scaling)
    builds = _counting_calls(monkeypatch, _InteractionDesign, "build")
    result, evaluate = _PUBLIC[public](case, _get_dist("logistic"))
    assert builds() == 1
    assert_array_equal(result, evaluate(_build(case)))


@pytest.mark.parametrize(
    "name",
    [
        "_ll_interaction_none",
        "_ll_and_grad_interaction_none",
        "_interaction_nll",
        "_interaction_nll_and_grad",
        "_hessian_interaction",
        "_score_matrix_interaction",
    ],
)
def test_no_free_interaction_kernel_remains(name: str) -> None:
    assert not hasattr(likelihood, name)
    assert not hasattr(opt, name)


def test_the_design_refuses_a_hessian_off_the_monotone_cone() -> None:
    case = _case("none", offset=False)
    design = _build(case)
    flat = case["theta"].copy()
    flat[:] = 0.0
    with pytest.raises(InfeasibleParameterError, match="∂h/∂y > 0"):
        design.hessian(flat, _get_dist("normal"))
