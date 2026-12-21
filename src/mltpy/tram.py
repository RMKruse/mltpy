"""Convenience layer for common conditional transformation models.

This module provides pre-configured wrappers around
:class:`~mltpy.model.ConditionalTransformationModel` / :class:`~mltpy.model.MLT`
that mirror the R ``tram`` package (Hothorn).  Users working with these classes
never need to import :class:`~mltpy.basis.BernsteinBasis`,
:class:`~mltpy.variables.CensoringType`, or
:class:`~mltpy.optimizer.OptimizerConfig` directly.

Classes
-------
BoxCox
    Box-Cox transformation model for continuous outcomes with exact observations.
Coxph
    Cox proportional hazards model for right-censored survival data.
Lehmann
    Lehmann (proportional reverse-time hazards) model for right-censored data.
Colr
    Continuous outcome logistic regression — uses a logistic base distribution.
Lm
    Normal linear regression as a CTM (order=1 Bernstein, normal base).
Survreg
    Parametric survival model on the log-time scale (R ``tram::Survreg``).
Polr
    Proportional-odds ordinal regression for ordered responses (R ``tram::Polr``).

Sign of β
---------
mltpy fits ``h(y) + x·β`` in every model, while R ``tram`` fits
``h(y) − x·β`` for ``BoxCox``, ``Lehmann``, ``Lm``, ``Survreg`` and ``Polr``
(its ``negative = TRUE``) and ``h(y) + x·β`` for ``Coxph`` and ``Colr``.
Every class here has a ``beta_`` property: the fitted shift coefficients
with R ``tram``'s sign, equal to ``coef()`` of the matching ``tram`` fit,
of shape ``(q_d,)`` (``(0,)`` without ``X``) and read-only.  It raises
``NotFittedError`` before :meth:`fit` and ``NotImplementedError`` on a model
fitted with ``interacting=``, which has no β block.  ``theta_`` keeps
mltpy's sign, as do :attr:`Polr.coef_` and the ``summary()`` tables;
:attr:`Lm.coef_` is the ``lm`` coefficient.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm as _norm

from mltpy._covariance import standard_errors
from mltpy._transformation import ShiftTransformation
from mltpy.basis import (
    BernsteinBasis,
    InteractionBasis,
    LogBernsteinBasis,
    OneHotBasis,
    OrdinalBasis,
)
from mltpy.likelihood import BaseDistribution, _get_dist, _log_diff_ndtr
from mltpy.model import MLT, ConditionalTransformationModel
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoringType, OrderedVariable

# ---------------------------------------------------------------------------
# Shared Wald-table helper
# ---------------------------------------------------------------------------


def _format_wald_table(
    names: Sequence[str],
    estimates: NDArray[np.float64],
    standard_errors: NDArray[np.float64],
) -> str:
    """Format a Wald-style coefficient table.

    Columns: ``Estimate``, ``Std. Error``, ``z value``, ``Pr(>|z|)``.  Used by
    both :class:`_TramModel.summary` and :class:`Polr.summary`.
    """
    name_width = max((len(n) for n in names), default=4)
    name_width = max(name_width, 4)
    valid = np.isfinite(standard_errors) & (standard_errors > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = estimates / standard_errors
        pvals = 2.0 * _norm.sf(np.abs(z))
    header = (
        f"  {'':<{name_width}}  {'Estimate':>10}  {'Std. Error':>10}  "
        f"{'z value':>8}  {'Pr(>|z|)':>9}"
    )
    rows = [header]
    for name, b, s, zv, pv, ok in zip(
        names, estimates, standard_errors, z, pvals, valid
    ):
        if ok:
            zv_str = f"{zv:>8.3f}"
            pv_str = f"{pv:>9.4g}"
        else:
            zv_str = f"{'NA':>8}"
            pv_str = f"{'NA':>9}"
        rows.append(
            f"  {name:<{name_width}}  {b:>10.4f}  {s:>10.4f}  {zv_str}  {pv_str}"
        )
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# β with R tram's sign
# ---------------------------------------------------------------------------


class _TramBeta(ConditionalTransformationModel):
    """``beta_``: the shift coefficients with R ``tram``'s sign.

    mltpy always fits ``h(y) + x·β``.  Each wrapper declares, in
    :attr:`_negative`, the value of R ``tram``'s ``negative`` argument for
    the matching ``tram`` function: ``True`` where ``tram`` fits
    ``h(y) − x·β`` (``BoxCox``, ``Lehmann``, ``Lm``, ``Survreg``, ``Polr``),
    ``False`` where it fits ``h(y) + x·β`` (``Coxph``, ``Colr``).  Not part
    of the public API.
    """

    _negative: ClassVar[bool]
    """R ``tram``'s ``negative`` argument for this wrapper (checked against
    ``tram`` 1.4.7)."""

    @property
    def beta_(self) -> NDArray[np.float64]:
        """Fitted shift coefficients ``β`` with R ``tram``'s sign.

        Equal to ``coef()`` of the matching R ``tram`` fit, so it needs no
        sign flip for comparison with R: mltpy's own ``β`` (the
        ``theta_[p : p + q_d]`` block of ``h(y) + x·β``) negated where
        ``tram`` fits ``h(y) − x·β`` (``BoxCox``, ``Lehmann``, ``Lm``,
        ``Survreg``, ``Polr``) and unchanged where it fits ``h(y) + x·β``
        (``Coxph``, ``Colr``).  Like :attr:`gamma_`, a read-only array.

        Returns
        -------
        NDArray of shape ``(q_d,)``, the number of columns of ``X`` at
        :meth:`fit`; shape ``(0,)`` when no ``X`` was supplied.

        Raises
        ------
        NotFittedError
            If accessed before :meth:`fit`.
        NotImplementedError
            If the model was fitted with ``interacting=``: the layout
            ``[vec_C(Θ) | γ]`` has no ``β`` block.

        Notes
        -----
        ``tram`` writes the shift as ``h(y) − x·β_R`` when ``negative =
        TRUE`` and as ``h(y) + x·β_R`` otherwise.  Matching either with
        mltpy's ``h(y) + x·β`` gives ``β_R = −β`` and ``β_R = β``;
        ``beta_`` is ``β_R``.

        Examples
        --------
        >>> import numpy as np
        >>> from mltpy.tram import BoxCox
        >>> rng = np.random.default_rng(0)
        >>> x = rng.normal(size=(200, 1))
        >>> y = 1.0 + 0.5 * x[:, 0] + rng.normal(size=200)
        >>> model = BoxCox(support=(y.min() - 0.1, y.max() + 0.1), order=3)
        >>> model.fit(y, X=x)
        >>> model.beta_  # tram::BoxCox's sign: positive, as y rises with x
        """
        self._check_is_fitted()
        if isinstance(self.basis, InteractionBasis):
            raise NotImplementedError(
                "beta_ is undefined under interacting=: the layout "
                "[vec_C(Theta) | gamma] has no beta block. Expected a "
                "shift-basis model; use Theta_ or gamma_ instead."
            )
        beta = self._shift_transformation().beta
        out = -beta if self._negative else beta.copy()
        out.flags.writeable = False
        return out


# ---------------------------------------------------------------------------
# Internal base class
# ---------------------------------------------------------------------------


class _TramModel(_TramBeta, MLT):
    """Base class for all tram convenience models.

    Extends :class:`~mltpy.model.MLT` with a diagnostic summary and an
    optional matplotlib plot.  Not part of the public API.
    """

    def __repr__(self) -> str:
        name = type(self).__name__
        cens = self.censoring if self.censoring is not None else CensoringType.NONE
        censoring = cens.name
        if self.is_fitted_:
            if self.result_ is None:
                raise RuntimeError("Unexpected None result_ for fitted model")
            ll = self.result_.log_likelihood
            return (
                f"{name}(order={self._order}, support={self._support}, "
                f"censoring={censoring}, fitted=True, ll={ll:.2f})"
            )
        return (
            f"{name}(order={self._order}, support={self._support}, "
            f"censoring={censoring}, fitted=False)"
        )

    def summary(self) -> str:
        """Return a formatted diagnostic string.

        When covariates are present the output includes a Wald coefficient
        table for the shift terms ``β``, with the columns of R
        ``tram::summary``: ``Estimate``, ``Std. Error``, ``z value``,
        ``Pr(>|z|)``.  The estimates are mltpy's ``β`` (``h(y) + x·β``), not
        R's: where ``tram`` fits ``h(y) − x·β`` (``BoxCox``, ``Lehmann``,
        ``Lm``, ``Survreg``), ``Estimate`` and ``z value`` are the negatives
        of R's, while ``Std. Error`` and ``Pr(>|z|)`` agree; :attr:`beta_`
        has R's sign.  Models
        fitted with ``scaling=`` add a *Scaling coefficients* table for ``γ``
        (on :class:`~mltpy.basis.InteractionBasis` models too, where it is
        the only table).  Baseline coefficients ``theta_b`` (or ``Θ``) are
        treated as nuisance and not tabulated — they are constrained
        (monotone) and the corresponding Wald z-tests are not meaningful.

        Returns
        -------
        str
            Multi-line summary suitable for printing.

        Examples
        --------
        >>> model = BoxCox(support=(0.0, 10.0)).fit(y)
        >>> print(model.summary())
        """
        lines = [
            f"Model:        {type(self).__name__}",
            f"Support:      {self._support}",
            f"Basis order:  {self._order}",
            f"Fitted:       {'Yes' if self.is_fitted_ else 'No'}",
        ]
        if self.is_fitted_:
            if self.result_ is None:
                raise RuntimeError("Unexpected None result_ for fitted model")
            lines += [
                f"Log-lik:      {self.result_.log_likelihood:.4f}",
                f"AIC:          {self.aic():.4f}",
                f"BIC:          {self.bic():.4f}",
                f"Converged:    {'Yes' if self.result_.converged else 'No'}",
                f"n_restarts:   {self.result_.n_restarts}",
            ]
            table = self._coef_table()
            if table is not None:
                lines += ["", "Coefficients:", table]
        return "\n".join(lines)

    def _coef_table(self) -> str | None:
        """Format Wald coefficient tables for the ``β`` (and ``γ``) blocks.

        Returns ``None`` when the fitted model has neither shift nor scaling
        coefficients, and a placeholder line if the Hessian is singular so
        that standard errors cannot be computed.  When the model was fitted
        with ``scaling=`` (γ block present), the scaling coefficients are
        tabulated below the shift coefficients under a ``Scaling
        coefficients`` heading.  An :class:`~mltpy.basis.InteractionBasis`
        model has no flat ``beta`` block (layout ``[vec_C(Θ) | γ]``, ADR
        0003), so only its ``γ`` block — if any — is tabulated; ``Θ``, like
        ``theta_b``, is constrained nuisance and stays untabulated.
        """
        if self.theta_ is None:
            return None
        t = self._transformation()
        # γ is the trailing block on both layouts; only the shift layout
        # has a β block.
        gamma = t.gamma
        q_s = gamma.size
        if isinstance(t, ShiftTransformation):
            beta, p, q_d = t.beta, t.p, t.q_d
        else:
            beta, p, q_d = gamma[:0], 0, 0
        if q_d <= 0 and q_s <= 0:
            return None

        try:
            se = standard_errors(self._vcov("active"))
        except RuntimeError:
            return "  [Standard errors not available: Hessian matrix is singular.]"

        sections: list[str] = []
        if q_d > 0:
            names = self.feature_names_in_ or [f"X{j + 1}" for j in range(q_d)]
            sections.append(_format_wald_table(names, beta, se[p : p + q_d]))
        if q_s > 0:
            s_names = self.scaling_feature_names_in_ or [
                f"X{j + 1}" for j in range(q_s)
            ]
            sections.append("Scaling coefficients:")
            # γ is the trailing q_s block on both layouts.
            sections.append(_format_wald_table(s_names, gamma, se[-q_s:]))
        return "\n".join(sections)

    def plot(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None = None,
        ax: Any = None,
    ) -> Any | list[Any]:
        """Plot the estimated CDF and density side by side.

        Parameters
        ----------
        y:
            Response values at which to evaluate the model.  Must lie within
            ``basis.support``.
        X:
            Ignored — only the covariate-free baseline is plotted.  Accepted
            for signature compatibility with the base class.  Models fitted
            with ``interacting=`` or ``scaling=`` need covariates for every
            prediction and so cannot be plotted here; call :meth:`predict`
            with ``X_new`` / ``X_scale_new`` instead.
        ax:
            Optional 2-tuple ``(ax_cdf, ax_pdf)`` of ``matplotlib.axes.Axes``,
            or a single ``matplotlib.axes.Axes`` instance. If a single axes is
            provided, only the CDF is plotted. If ``None``, a new figure with
            two subplots is created automatically.

        Returns
        -------
        list of matplotlib.axes.Axes, or matplotlib.axes.Axes
            Returns ``[ax_cdf, ax_pdf]`` if two panels are plotted, otherwise
            returns the single ``ax_cdf``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ImportError
            If matplotlib is not installed.
        TypeError
            If ``ax`` is provided but cannot be unpacked into two axes, nor used
            as a single axes.
        ValueError
            If the model was fitted with ``interacting=`` or ``scaling=``
            (predictions need ``X_new`` / ``X_scale_new``).
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib is required for plot(). "
                "Install with: pip install 'mltpy[plots]'"
            )

        self._check_is_fitted()
        y_arr = np.asarray(y, dtype=float).ravel()
        y_sorted = np.sort(y_arr)

        cdf = self.predict(y_sorted, what="distribution")
        pdf = self.predict(y_sorted, what="density")

        if ax is not None:
            if isinstance(ax, tuple) and len(ax) == 2:
                ax_cdf, ax_pdf = ax
            elif hasattr(ax, "plot"):
                ax_cdf = ax
                ax_pdf = None
            else:
                raise TypeError(
                    "ax must be a 2-tuple (ax_cdf, ax_pdf) or a single Axes"
                ) from None
            fig = None
        else:
            fig, (ax_cdf, ax_pdf) = plt.subplots(1, 2, figsize=(10, 4))

        ax_cdf.plot(y_sorted, cdf)
        ax_cdf.set_xlabel("y")
        ax_cdf.set_ylabel("F(y)")
        ax_cdf.set_title(f"{type(self).__name__} — CDF")

        if ax_pdf is not None:
            ax_pdf.plot(y_sorted, pdf)
            ax_pdf.set_xlabel("y")
            ax_pdf.set_ylabel("f(y)")
            ax_pdf.set_title(f"{type(self).__name__} — Density")

        if fig is not None:
            fig.tight_layout()

        if ax_pdf is None:
            return ax_cdf
        return [ax_cdf, ax_pdf]

    def fitted_transformation(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the baseline transformation ``h₀(y) = B_k(y) @ theta_b``.

        Despite its name, this is the baseline transformation, not the
        transformation ``h(y|x)``: it carries no shift, no scaling and no
        offset (see ``GLOSSARY.md``).  It is the monotone function that maps
        the observed response scale to the latent scale of the base
        distribution, useful for visualising the shape of the estimated
        transformation; :meth:`predict` with ``what="trafo"`` returns
        ``h(y|x)``.  On :class:`Survreg` the basis is the
        log-time :class:`~mltpy.basis.LogBernsteinBasis`, so the result is
        ``h₀(y) = B(log y) @ theta_b``.

        Parameters
        ----------
        y:
            Response values within ``basis.support``.

        Returns
        -------
        NDArray of shape ``(len(y),)``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        NotImplementedError
            If the model uses an :class:`~mltpy.basis.InteractionBasis`,
            which has no contiguous ``theta_b`` block.
        """
        self._check_is_fitted()
        if isinstance(self.basis, InteractionBasis):
            raise NotImplementedError(
                "fitted_transformation() is not supported for InteractionBasis "
                "models: they have no contiguous theta_b block. Expected a "
                "shift-basis model (BernsteinBasis, or Survreg's "
                "LogBernsteinBasis)."
            )
        return self._shift_transformation().baseline(y)

    @property
    def feature_names_scaling_(self) -> list[str]:
        """Column names of the scaling-design matrix supplied at fit time.

        Populated from a ``pandas.DataFrame`` column index when available,
        otherwise ``["X1", "X2", ...]``.

        Raises
        ------
        NotFittedError
            If accessed before :meth:`fit`.
        ValueError
            If the model was constructed without ``scaling=``.
        """
        self._check_is_fitted()
        if self.scaling is None:
            raise ValueError(
                "Model was not fitted with scaling=; "
                "feature_names_scaling_ is undefined."
            )
        names = self.scaling_feature_names_in_
        if names is None:
            q_s = self.scaling.shape[1]
            return [f"X{j + 1}" for j in range(q_s)]
        return names


class _SurvivalMixin(_TramModel):
    """Survival/hazard accessors shared by the time-to-event tram models.

    Provides :meth:`survival` and :meth:`hazard` for :class:`Coxph`,
    :class:`Lehmann`, and :class:`Survreg`.  All three accept an optional
    ``X_scale`` argument so the public surface is coherent across the
    family; for models fitted without ``scaling=`` a non-``None``
    ``X_scale`` is rejected by :meth:`predict`.  Not part of the public
    API.
    """

    def survival(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
        X_scale: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Estimate the survival function S(y|x) = P(Y > y | x).

        Parameters
        ----------
        y:
            Time points within ``basis.support``.
        X:
            Optional covariate matrix of shape ``(m, q_d)``; for models
            fitted with ``interacting=``, the (required) interacting
            covariate.
        offset:
            Optional per-observation offset added to ``h``.
        X_scale:
            New-data scaling-design matrix of shape ``(m, q_s)``, required
            when the model was fitted with ``scaling=`` and rejected
            otherwise.  Threaded through to :meth:`predict` as
            ``X_scale_new``.

        Returns
        -------
        NDArray of shape ``(m,)`` with values in ``[0, 1]``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.

        Notes
        -----
        Equal to :meth:`predict` with ``what="survivor"``: the base
        distribution's survivor function ``S(h(y|x))`` is evaluated directly,
        as R ``mlt``'s ``smlt`` does with ``lower.tail = FALSE``, never as
        ``1 − F(h(y|x))``. In the upper tail, where ``F`` rounds to 1, the
        difference would be 0 although ``S`` is representable; for
        :class:`Coxph`, ``S = exp(−exp(h))``.
        """
        return self.predict(
            y,
            X_new=X,
            what="survivor",
            offset_new=offset,
            X_scale_new=X_scale,
        )

    def hazard(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
        X_scale: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Estimate the hazard rate h(y) = f(y|x) / S(y|x).

        Parameters
        ----------
        y:
            Time points within ``basis.support``.
        X:
            Optional covariate matrix of shape ``(m, q_d)``; for models
            fitted with ``interacting=``, the (required) interacting
            covariate.
        offset:
            Optional per-observation offset added to ``h``.
        X_scale:
            New-data scaling-design matrix of shape ``(m, q_s)``, required
            when the model was fitted with ``scaling=`` and rejected
            otherwise.  Threaded through to :meth:`predict` as
            ``X_scale_new``.

        Returns
        -------
        NDArray of shape ``(m,)`` with non-negative values.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        """
        return self.predict(
            y,
            X_new=X,
            what="hazard",
            offset_new=offset,
            X_scale_new=X_scale,
        )


# ---------------------------------------------------------------------------
# BoxCox
# ---------------------------------------------------------------------------


class BoxCox(_TramModel):
    """Box-Cox transformation model for continuous outcomes.

    Fits a flexible, monotone transformation h(y) that maps the response
    distribution to a standard normal.  Useful as a non-parametric
    generalisation of the classical Box-Cox power transform when the
    normality assumption for linear regression is violated.

    Pass ``interacting`` to fit a *stratified* (or fully-interacting)
    Box-Cox model where the transformation itself depends on the covariate
    via the tensor product ``h(y | x) = (a(y) ⊗ b(x))ᵀ vec(Θ)`` — the
    analogue of R ``tram::BoxCox(y | s ~ 1)``.  See ADR 0001 and
    :class:`~mltpy.basis.InteractionBasis` for the parameter-vector layout
    and the column-wise monotonicity strategy.

    Parameters
    ----------
    support:
        Closed interval ``(a, b)`` covering all observed values.
    order:
        Polynomial degree of the Bernstein basis.  Defaults to 6.
    optimizer_config:
        Optimisation settings.  If ``None``, library defaults are used.
    censoring:
        Censoring type of the response data.  Defaults to
        :attr:`~mltpy.variables.CensoringType.NONE`.  Pass
        :attr:`~mltpy.variables.CensoringType.RIGHT`,
        :attr:`~mltpy.variables.CensoringType.LEFT`, or
        :attr:`~mltpy.variables.CensoringType.INTERVAL` together with a
        :class:`~mltpy.variables.CensoredData` ``y`` to fit the censored
        Box-Cox likelihood.
    interacting:
        Optional x-basis (:class:`~mltpy.basis.BernsteinBasis`,
        :class:`~mltpy.basis.OrdinalBasis`, or
        :class:`~mltpy.basis.OneHotBasis` for a categorical stratum).  When
        provided, the model is fit as
        ``ConditionalTransformationModel(InteractionBasis(BernsteinBasis(...),
        interacting))`` instead of the standard shift model, and :meth:`fit`
        / :meth:`predict` take the interacting covariate as ``X`` /
        ``X_new``.  Only exact (uncensored) responses are supported on this
        path: pass an array, or a :class:`~mltpy.variables.CensoredData`
        without censored rows; censored rows raise ``NotImplementedError``.
        As on the shift path, the data decide: a plain array is fitted as
        exact responses whatever ``censoring`` says.
        :meth:`fitted_transformation` is unavailable (there is no single
        baseline transformation); use :attr:`Theta_` or
        ``predict(what="trafo")``.
    scaling:
        Optional scaling-design matrix of shape ``(n, q_s)`` mirroring
        R ``tram::BoxCox(..., scale=~x_s)``.  Threads through to the
        scaled-baseline likelihood (issue #71) and the scaled-predict
        path (issue #72).  When supplied, the fitted parameter vector
        gains a γ block (length ``q_s``) exposed as :attr:`gamma_`, and
        :meth:`predict` requires ``X_scale_new``.  Sign-aligned with the
        R ``scale=`` block (ADR 0002, Decision 5); see
        ``docs/adr/0002-scaling-terms.md``.  May be combined with
        ``interacting=`` (ADR 0003, issue #107) to fit
        ``Φ⁻¹ F(y | x, x_s) = ([a(y) ⊗ b(x)]ᵀ vec(Θ)) · exp(0.5 · x_s · γ)``,
        the analogue of R ``tram::BoxCox(y | s ~ 1 | z)`` (class
        ``stram``): ``theta_ = [vec_C(Θ) | γ]`` with Θ exposed as
        :attr:`Theta_` and γ as :attr:`gamma_`, and :meth:`fit` emits a
        ``UserWarning`` flagging the path as experimental.

    Raises
    ------
    NotImplementedError
        From :meth:`fit`, when ``interacting=`` is set and ``y`` is a
        :class:`~mltpy.variables.CensoredData` with censored rows — the
        interaction likelihood covers exact responses only.

    Examples
    --------
    >>> from mltpy.tram import BoxCox
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = rng.lognormal(size=200)
    >>> model = BoxCox(support=(y.min(), y.max()))
    >>> model.fit(y)
    >>> cdf   = model.predict(y, what="distribution")
    >>> trafo = model.fitted_transformation(y)

    Stratified Box-Cox with a scaled baseline (three strata coded 0, 1, 2):

    >>> from mltpy.basis import OneHotBasis
    >>> s = rng.integers(0, 3, size=200)
    >>> z = rng.normal(size=(200, 1))
    >>> strat = BoxCox(support=(y.min(), y.max()), order=4,
    ...                interacting=OneHotBasis(K=3), scaling=z)
    >>> strat.fit(y, X=s)
    >>> strat.Theta_.shape, strat.gamma_.shape
    ((5, 3), (1,))
    >>> cdf = strat.predict(y[:5], X_new=s[:5], X_scale_new=z[:5])
    """

    _negative: ClassVar[bool] = True  # tram::BoxCox(negative = TRUE)

    def __init__(
        self,
        support: tuple[float, float],
        order: int = 6,
        optimizer_config: OptimizerConfig | None = None,
        censoring: CensoringType = CensoringType.NONE,
        interacting: BernsteinBasis | OrdinalBasis | OneHotBasis | None = None,
        scaling: NDArray[np.float64] | None = None,
    ) -> None:
        if interacting is None:
            super().__init__(
                order=order,
                support=support,
                censoring=censoring,
                optimizer_config=optimizer_config,
                base_distribution="normal",
                scaling=scaling,
            )
            return

        # Stratified Box-Cox: θ = vec_C(Θ), or [vec_C(Θ) | γ] when scaled
        # (ADR 0003).  The interaction likelihood is exact-data only, so
        # optimize() rejects genuinely censored rows.
        y_basis = BernsteinBasis(order=order, support=support)
        ib = InteractionBasis(y_basis=y_basis, x_basis=interacting)
        ConditionalTransformationModel.__init__(
            self,
            basis=ib,
            censoring=censoring,
            optimizer_config=optimizer_config,
            base_distribution="normal",
            scaling=scaling,
        )
        self._order = order
        self._support = support


# ---------------------------------------------------------------------------
# Coxph
# ---------------------------------------------------------------------------


class Coxph(_SurvivalMixin):
    """Cox proportional hazards model for right-censored survival data.

    Fits a monotone transformation h(t) under right-censoring using the
    minimum extreme value (``"min_extreme_value"``) base distribution, also
    known as the reversed Gumbel link. With covariates entering linearly,
    this parameterisation is equivalent to the classical Cox proportional
    hazards model. The baseline distribution is estimated
    non-parametrically via a Bernstein polynomial.

    Pass ``interacting`` to fit a *non-proportional* (stratified or
    fully-interacting) Cox model where the transformation itself depends
    on the covariate via the tensor product
    ``h(t | x) = (a(t) ⊗ b(x))ᵀ vec(Θ)``.  See ADR 0001 and
    :class:`~mltpy.basis.InteractionBasis` for the parameter-vector layout
    and the column-wise monotonicity strategy.

    Parameters
    ----------
    support:
        Closed interval ``(a, b)`` with ``a > 0`` and ``b`` at least as
        large as the longest observed follow-up time.
    order:
        Polynomial degree of the Bernstein basis on the response.  Defaults
        to 6.
    optimizer_config:
        Optimisation settings.  If ``None``, library defaults are used.
    interacting:
        Optional x-basis (:class:`~mltpy.basis.BernsteinBasis`,
        :class:`~mltpy.basis.OrdinalBasis`, or
        :class:`~mltpy.basis.InterceptBasis`).  When provided, the model
        is fit as ``MLT(InteractionBasis(BernsteinBasis(...), interacting))``
        instead of the standard shift model.  Only exact (non-censored)
        time data is currently supported on this path: pass event times as
        an array, or a :class:`~mltpy.variables.CensoredData` without
        censored rows; censored rows raise ``NotImplementedError``.
    scaling:
        Optional scaling-design matrix of shape ``(n, q_s)`` mirroring
        R ``tram::Coxph(Surv(y, event) ~ x_d | x_s)``.  Routes through to
        the scaled-baseline likelihood (#71) and the scaled-predict path
        (#72).  When supplied, the fit becomes a heteroskedastic /
        non-proportional-hazards Cox model
        ``log[-log S(t | x)] = h_0(t) · exp(x_s · γ) + x_d · β``: the
        hazard ratio between two ``x_s`` values varies with ``t`` (the
        proportional-hazards assumption is relaxed).  The fitted parameter
        vector gains a γ block exposed as :attr:`gamma_`, and the
        :meth:`survival`, :meth:`hazard`, and :meth:`predict` methods
        require ``X_scale`` / ``X_scale_new``.  Sign-aligned with R
        (ADR 0002, Decision 5).  May be combined with ``interacting=``
        (ADR 0003, issue #106) to fit
        ``log[-log S(t | x, x_s)] = ([a(t) ⊗ b(x)]ᵀ vec(Θ)) ·
        exp(0.5 · x_s · γ)``, the analogue of R ``tram``'s experimental
        ``stram`` route: ``theta_ = [vec_C(Θ) | γ]`` with Θ exposed as
        :attr:`Theta_` and γ as :attr:`gamma_`, and :meth:`fit` emits a
        ``UserWarning`` flagging the path as experimental.

    Raises
    ------
    NotImplementedError
        From :meth:`fit`, when ``interacting=`` is set and ``y`` is a
        :class:`~mltpy.variables.CensoredData` with censored rows — the
        interaction likelihood covers exact event times only.

    Examples
    --------
    >>> from mltpy.tram import Coxph
    >>> from mltpy.variables import CensoredData
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y_time   = rng.exponential(scale=2.0, size=200)
    >>> y_status = rng.binomial(1, 0.7, size=200).astype(bool)
    >>> cd = CensoredData.right_censored(y_time, censored=~y_status)
    >>> model = Coxph(support=(0.01, y_time.max()))
    >>> model.fit(cd)
    >>> surv = model.survival(y_time)
    """

    _negative: ClassVar[bool] = False  # tram::Coxph(negative = FALSE)

    def __init__(
        self,
        support: tuple[float, float],
        order: int = 6,
        optimizer_config: OptimizerConfig | None = None,
        interacting: BernsteinBasis | OrdinalBasis | None = None,
        scaling: NDArray[np.float64] | None = None,
    ) -> None:
        if interacting is None:
            super().__init__(
                order=order,
                support=support,
                censoring=CensoringType.RIGHT,
                optimizer_config=optimizer_config,
                base_distribution="min_extreme_value",
                scaling=scaling,
            )
            return

        # Non-proportional Cox: θ = vec_C(Θ), or [vec_C(Θ) | γ] when scaled
        # (ADR 0003).  The interaction likelihood is exact-data only, so
        # optimize() rejects genuinely censored rows.
        y_basis = BernsteinBasis(order=order, support=support)
        ib = InteractionBasis(y_basis=y_basis, x_basis=interacting)
        ConditionalTransformationModel.__init__(
            self,
            basis=ib,
            censoring=CensoringType.RIGHT,
            optimizer_config=optimizer_config,
            base_distribution="min_extreme_value",
            scaling=scaling,
        )
        self._order = order
        self._support = support


# ---------------------------------------------------------------------------
# Lehmann
# ---------------------------------------------------------------------------


class Lehmann(_SurvivalMixin):
    """Lehmann (proportional reverse-time hazards) model for right-censored data.

    Dual of :class:`Coxph`.  Fits a monotone transformation h(t) under
    right-censoring using the maximum extreme value (``"max_extreme_value"``)
    base distribution — the standard Gumbel distribution.  With covariates
    entering linearly this parameterisation satisfies
    ``-log F(t | x) = h(t) + x'β``, which is the Lehmann alternative
    (proportional reverse-time hazards) model.

    Parameters
    ----------
    support:
        Closed interval ``(a, b)`` with ``a > 0`` and ``b`` at least as
        large as the longest observed follow-up time.
    order:
        Polynomial degree of the Bernstein basis.  Defaults to 6.
    optimizer_config:
        Optimisation settings.  If ``None``, library defaults are used.

    Examples
    --------
    >>> from mltpy.tram import Lehmann
    >>> from mltpy.variables import CensoredData
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y_time   = rng.exponential(scale=2.0, size=200)
    >>> y_status = rng.binomial(1, 0.7, size=200).astype(bool)
    >>> cd = CensoredData.right_censored(y_time, censored=~y_status)
    >>> model = Lehmann(support=(0.01, y_time.max()))
    >>> model.fit(cd)
    >>> surv = model.survival(y_time)
    """

    _negative: ClassVar[bool] = True  # tram::Lehmann(negative = TRUE)

    def __init__(
        self,
        support: tuple[float, float],
        order: int = 6,
        optimizer_config: OptimizerConfig | None = None,
    ) -> None:
        super().__init__(
            order=order,
            support=support,
            censoring=CensoringType.RIGHT,
            optimizer_config=optimizer_config,
            base_distribution="max_extreme_value",
        )


# ---------------------------------------------------------------------------
# Colr
# ---------------------------------------------------------------------------


class Colr(_TramModel):
    """Continuous outcome logistic regression.

    Fits a monotone transformation h(y) such that h(Y|X) follows a standard
    logistic distribution.  Analogous to ordinal logistic regression but for
    continuous, fully observed outcomes.  Produces proportional-odds model
    when covariates are included.

    Pass ``interacting`` to fit a *non-proportional-odds* (stratified or
    fully-interacting) model where the transformation itself depends on the
    covariate via the tensor product ``h(y | x) = (a(y) ⊗ b(x))ᵀ vec(Θ)``,
    so ``logit F(y | x) = h(y | x)``.  See ADR 0001 and
    :class:`~mltpy.basis.InteractionBasis` for the parameter-vector layout
    and the column-wise monotonicity strategy.

    Parameters
    ----------
    support:
        Closed interval ``(a, b)`` covering all observed values.
    order:
        Polynomial degree of the Bernstein basis on the response.  Defaults
        to 6.
    optimizer_config:
        Optimisation settings.  If ``None``, library defaults are used.
    interacting:
        Optional x-basis (:class:`~mltpy.basis.BernsteinBasis` or
        :class:`~mltpy.basis.OrdinalBasis`).  When provided, the model is
        fit as ``MLT(InteractionBasis(BernsteinBasis(...), interacting))``
        instead of the standard shift model, with ``theta_ = vec_C(Θ)`` and
        Θ exposed as :attr:`Theta_`.  Pass the interacting covariate as
        ``X`` to :meth:`fit` and as ``X_new`` to :meth:`predict`.  Only
        exact data is supported on this path: pass responses as an array,
        or a :class:`~mltpy.variables.CensoredData` without censored rows;
        censored rows raise ``NotImplementedError``.
    scaling:
        Optional scaling-design matrix of shape ``(n, q_s)`` mirroring
        R ``tram::Colr(y ~ x_d | x_s)``.  Threads through to the
        scaled-baseline likelihood (#71) and the scaled-predict path
        (#72).  When supplied, the fit becomes a *heteroskedastic*
        continuous-outcome logistic regression with non-proportional
        log-odds — the log-odds gap between two ``x_s`` values varies
        with ``y`` (the proportional-odds assumption is relaxed).  The
        fitted parameter vector gains a γ block exposed as
        :attr:`gamma_`, and :meth:`predict` requires ``X_scale_new``.
        Sign-aligned with R (ADR 0002, Decision 5); see
        ``docs/adr/0002-scaling-terms.md``.  May be combined with
        ``interacting=`` (ADR 0003, issue #108) to fit
        ``logit F(y | x, x_s) = ([a(y) ⊗ b(x)]ᵀ vec(Θ)) ·
        exp(0.5 · x_s · γ)``, the analogue of R ``tram``'s experimental
        ``stram`` route: ``theta_ = [vec_C(Θ) | γ]`` with Θ exposed as
        :attr:`Theta_` and γ as :attr:`gamma_`, and :meth:`fit` emits a
        ``UserWarning`` flagging the path as experimental.

    Raises
    ------
    NotImplementedError
        From :meth:`fit`, when ``interacting=`` is set and ``y`` is a
        :class:`~mltpy.variables.CensoredData` with censored rows — the
        interaction likelihood covers exact responses only.

    Examples
    --------
    >>> from mltpy.tram import Colr
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = rng.logistic(loc=2.0, scale=0.5, size=200)
    >>> model = Colr(support=(y.min(), y.max()))
    >>> model.fit(y)
    >>> cdf = model.predict(y, what="distribution")

    Non-proportional odds with a scaled baseline (exact data only):

    >>> from mltpy.basis import BernsteinBasis
    >>> x = rng.uniform(0.0, 1.0, size=200)
    >>> x_s = rng.normal(size=(200, 1))
    >>> model = Colr(
    ...     support=(y.min() - 0.1, y.max() + 0.1),
    ...     order=2,
    ...     interacting=BernsteinBasis(order=1, support=(0.0, 1.0)),
    ...     scaling=x_s,
    ... )
    >>> model.fit(y, X=x)  # UserWarning: experimental path
    >>> model.Theta_.shape, model.gamma_.shape
    ((3, 2), (1,))
    >>> cdf = model.predict(y, X_new=x, X_scale_new=x_s, what="distribution")
    """

    _negative: ClassVar[bool] = False  # tram::Colr(negative = FALSE)

    def __init__(
        self,
        support: tuple[float, float],
        order: int = 6,
        optimizer_config: OptimizerConfig | None = None,
        interacting: BernsteinBasis | OrdinalBasis | None = None,
        scaling: NDArray[np.float64] | None = None,
    ) -> None:
        if interacting is None:
            super().__init__(
                order=order,
                support=support,
                censoring=CensoringType.NONE,
                optimizer_config=optimizer_config,
                base_distribution="logistic",
                scaling=scaling,
            )
            return

        # Non-proportional odds: θ = vec_C(Θ), or [vec_C(Θ) | γ] when scaled
        # (ADR 0003).  The interaction likelihood is exact-data only, so
        # optimize() rejects genuinely censored rows.
        y_basis = BernsteinBasis(order=order, support=support)
        ib = InteractionBasis(y_basis=y_basis, x_basis=interacting)
        ConditionalTransformationModel.__init__(
            self,
            basis=ib,
            censoring=CensoringType.NONE,
            optimizer_config=optimizer_config,
            base_distribution="logistic",
            scaling=scaling,
        )
        self._order = order
        self._support = support


# ---------------------------------------------------------------------------
# Lm
# ---------------------------------------------------------------------------


class Lm(_TramModel):
    r"""Normal linear regression expressed as a CTM.

    Fixes the Bernstein basis to ``order=1`` and the base distribution to
    standard normal.  With these constraints the transformation
    :math:`h(y) = \theta_0 (1-u) + \theta_1 u`, where
    :math:`u = (y-a)/(b-a)`, is affine, so the CTM
    :math:`h(Y) - \beta^\top X \sim \mathcal{N}(0,1)` is exactly equivalent
    to the classical normal linear model
    :math:`Y = \mu + \gamma^\top X + \varepsilon`,
    :math:`\varepsilon \sim \mathcal{N}(0, \sigma^2)`.

    The mapping between CTM and lm parameters is

    .. math::

        \hat{\sigma} &= (b - a) / (\theta_1 - \theta_0), \\
        \hat{\mu}    &= a - \theta_0 \hat{\sigma}, \\
        \hat{\gamma} &= -\hat{\sigma} \, \beta_{\mathrm{ctm}}.

    The minus sign on :math:`\hat{\gamma}` reflects mltpy's internal shift
    convention ``h(y) + X @ beta = z`` (the R ``tram`` package uses
    ``h(y) - X @ beta = z``, hence R's :math:`\beta` equals
    :math:`-\beta_{\mathrm{ctm}}`).

    Note that :math:`\hat{\sigma}` is the MLE, which differs from the
    unbiased OLS estimator returned by ``lm()`` by a factor
    :math:`\sqrt{(n-p)/n}`.

    These are exposed via :attr:`sigma_`, :attr:`intercept_`, and
    :attr:`coef_` (sklearn-style fitted attributes).

    Pass ``interacting`` to fit a *stratified* (or fully-interacting) normal
    linear model where the transformation itself depends on the covariate
    via the tensor product ``h(y | x) = (a(y) ⊗ b(x))ᵀ vec(Θ)`` — the
    analogue of R ``tram::Lm(y | s ~ 1)``.  With the order-1 Bernstein
    ``a(y)``, ``h`` stays affine in ``y`` but its intercept and slope vary
    with ``x``: ``Y | x`` is normal with an ``x``-dependent mean *and*
    standard deviation.  See ADR 0001 and
    :class:`~mltpy.basis.InteractionBasis` for the parameter-vector layout
    and the column-wise monotonicity strategy.

    Parameters
    ----------
    support:
        Closed interval ``(a, b)`` covering all observed response values.
    optimizer_config:
        Optimisation settings.  If ``None``, library defaults are used.
    interacting:
        Optional x-basis (:class:`~mltpy.basis.BernsteinBasis`,
        :class:`~mltpy.basis.OrdinalBasis`, or
        :class:`~mltpy.basis.OneHotBasis` for a categorical stratum).  When
        provided, the model is fit as
        ``ConditionalTransformationModel(InteractionBasis(BernsteinBasis(1,
        support), interacting))`` instead of the standard shift model, with
        ``theta_ = vec_C(Θ)`` and Θ (shape ``(2, q)``) exposed as
        :attr:`Theta_`.  :meth:`fit` / :meth:`predict` take the interacting
        covariate as ``X`` / ``X_new``.  Only exact (uncensored) responses
        are supported on this path: pass an array, or a
        :class:`~mltpy.variables.CensoredData` without censored rows;
        censored rows raise ``NotImplementedError``.  There is no single
        lm-equivalent ``(σ, μ, coef)`` triple, so :attr:`sigma_`,
        :attr:`intercept_`, :attr:`coef_` and :meth:`fitted_transformation`
        raise ``NotImplementedError``; use :attr:`Theta_` or
        ``predict(what="trafo")``.
    scaling:
        Optional scaling-design matrix of shape ``(n, q_s)`` mirroring
        R ``tram::Lm(y ~ x_d | x_s, ..., scale = ~x_s)``.  When supplied,
        the fitted model is heteroskedastic — the constant-variance
        closed-form mapping to :attr:`sigma_` / :attr:`intercept_` /
        :attr:`coef_` no longer applies, and those properties raise
        ``NotImplementedError`` pointing at :attr:`gamma_`.  Use
        :meth:`predict` with ``X_scale_new`` for inference, and access
        the scaling-block coefficients via :attr:`gamma_`.  Sign-aligned
        with R (ADR 0002, Decision 5).  May be combined with
        ``interacting=`` (ADR 0003, issue #109) to fit
        ``Φ⁻¹ F(y | x, x_s) = ([a(y) ⊗ b(x)]ᵀ vec(Θ)) · exp(0.5 · x_s · γ)``,
        the analogue of R ``tram::Lm(y | s ~ 1 | z)`` (class ``stram``):
        ``theta_ = [vec_C(Θ) | γ]`` with Θ exposed as :attr:`Theta_` and γ
        as :attr:`gamma_`, and :meth:`fit` emits a ``UserWarning`` flagging
        the path as experimental.

    Raises
    ------
    NotImplementedError
        From :meth:`fit`, when ``interacting=`` is set and ``y`` is a
        :class:`~mltpy.variables.CensoredData` with censored rows — the
        interaction likelihood covers exact responses only.

    Notes
    -----
    The Bernstein order is fixed at ``1`` by construction; passing an
    ``order`` keyword raises ``TypeError``.  This holds on the interacting
    path too: R ``tram::Lm`` uses the polynomial basis ``(1, y)``, which
    spans the same affine functions as the order-1 Bernstein basis on
    ``(a, b)`` (``θ0 = c0 + c1·a``, ``θ1 = c0 + c1·b``), so γ, the
    log-likelihood and all predictions are directly comparable.

    Examples
    --------
    >>> import numpy as np
    >>> from mltpy.tram import Lm
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=200)
    >>> y = 2.0 + 3.0 * x + rng.normal(scale=0.5, size=200)
    >>> model = Lm(support=(y.min() - 0.1, y.max() + 0.1))
    >>> model.fit(y, X=x.reshape(-1, 1))
    >>> # OLS cross-check
    >>> A = np.c_[np.ones_like(x), x]
    >>> beta_ols, *_ = np.linalg.lstsq(A, y, rcond=None)
    >>> np.allclose([model.intercept_, model.coef_[0]], beta_ols, atol=0.05)
    True

    Stratified normal linear model with a scaled baseline (three strata
    coded 0, 1, 2):

    >>> from mltpy.basis import OneHotBasis
    >>> s = rng.integers(0, 3, size=200)
    >>> z = rng.normal(size=(200, 1))
    >>> strat = Lm(support=(y.min() - 0.1, y.max() + 0.1),
    ...            interacting=OneHotBasis(K=3), scaling=z)
    >>> strat.fit(y, X=s)  # UserWarning: experimental path
    >>> strat.Theta_.shape, strat.gamma_.shape
    ((2, 3), (1,))
    >>> cdf = strat.predict(y[:5], X_new=s[:5], X_scale_new=z[:5])
    """

    _negative: ClassVar[bool] = True  # tram::Lm(negative = TRUE)

    def __init__(
        self,
        support: tuple[float, float],
        optimizer_config: OptimizerConfig | None = None,
        interacting: BernsteinBasis | OrdinalBasis | OneHotBasis | None = None,
        scaling: NDArray[np.float64] | None = None,
    ) -> None:
        if interacting is None:
            super().__init__(
                order=1,
                support=support,
                censoring=CensoringType.NONE,
                optimizer_config=optimizer_config,
                base_distribution="normal",
                scaling=scaling,
            )
            return

        # Stratified Lm: θ = vec_C(Θ), or [vec_C(Θ) | γ] when scaled
        # (ADR 0003).  The interaction likelihood is exact-data only, so
        # optimize() rejects genuinely censored rows.
        y_basis = BernsteinBasis(order=1, support=support)
        ib = InteractionBasis(y_basis=y_basis, x_basis=interacting)
        ConditionalTransformationModel.__init__(
            self,
            basis=ib,
            censoring=CensoringType.NONE,
            optimizer_config=optimizer_config,
            base_distribution="normal",
            scaling=scaling,
        )
        self._order = 1
        self._support = support

    def _baseline(self) -> tuple[float, float]:
        """Return the two baseline Bernstein coefficients (theta_0, theta_1)."""
        self._check_is_fitted()
        theta_b = self._shift_transformation().theta_b
        return float(theta_b[0]), float(theta_b[1])

    _SCALING_NOT_IMPLEMENTED_MSG = (
        "{prop} is undefined under scaling=: the constant-variance "
        "closed-form mapping from CTM to lm parameters no longer applies "
        "when sigma depends on x_s via gamma. Use gamma_, beta_ (the "
        "shift coefficients with tram::Lm's sign) or predict() instead "
        "(see docs/adr/0002-scaling-terms.md)."
    )

    _INTERACTING_NOT_IMPLEMENTED_MSG = (
        "{prop} is undefined under interacting=: the intercept and slope "
        "of the transformation vary with x, so there is no single "
        "(sigma, intercept, coef) mapping to an lm. Use Theta_ (one "
        "(theta_0, theta_1) column per x-basis function) or predict() "
        "instead (see docs/adr/0001-tensor-product-interaction-basis.md)."
    )

    def _check_closed_form(self, prop: str) -> None:
        """Raise unless the constant-variance lm mapping applies.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        NotImplementedError
            If the model was fitted with ``interacting=`` or ``scaling=``.
        """
        self._check_is_fitted()
        if isinstance(self.basis, InteractionBasis):
            raise NotImplementedError(
                self._INTERACTING_NOT_IMPLEMENTED_MSG.format(prop=prop)
            )
        if self.scaling is not None:
            raise NotImplementedError(
                self._SCALING_NOT_IMPLEMENTED_MSG.format(prop=prop)
            )

    @property
    def sigma_(self) -> float:
        """Estimated residual standard deviation of the equivalent lm.

        Computed as ``(b - a) / (theta_1 - theta_0)``.

        Raises
        ------
        NotFittedError
            If accessed before :meth:`fit`.
        NotImplementedError
            If the model was fitted with ``scaling=`` — the residual
            standard deviation is no longer constant in ``x_s`` and the
            scalar closed-form mapping is undefined.  Use :attr:`gamma_`
            and :meth:`predict` instead.  Likewise with ``interacting=``,
            where intercept and slope vary with ``x``; use :attr:`Theta_`.
        RuntimeError
            If the fit is degenerate with ``theta_[1] == theta_[0]``, which
            is feasible under the non-strict monotonicity constraint but
            leaves the lm-equivalence mapping undefined.
        """
        self._check_closed_form("sigma_")
        t0, t1 = self._baseline()
        a, b = self._support
        denom = t1 - t0
        if denom == 0.0:
            raise RuntimeError(
                "Degenerate Lm fit: theta_[1] == theta_[0] (denom = 0). "
                "The fitted transformation is constant "
                "on the support, so sigma_, intercept_, and coef_ are "
                "undefined. Check the fit diagnostics (support, data "
                "scale, optimiser convergence)."
            )
        return (b - a) / denom

    @property
    def intercept_(self) -> float:
        """Estimated intercept of the equivalent lm.

        Computed as ``a - theta_0 * sigma_``.

        Raises
        ------
        NotFittedError
            If accessed before :meth:`fit`.
        NotImplementedError
            If the model was fitted with ``interacting=`` or ``scaling=``
            — see :attr:`sigma_`.
        """
        self._check_closed_form("intercept_")
        t0, _ = self._baseline()
        a, _ = self._support
        return a - t0 * self.sigma_

    @property
    def coef_(self) -> NDArray[np.float64]:
        """Estimated regression coefficients of the equivalent lm.

        Computed as ``-sigma_ * beta_ctm``, where ``beta_ctm`` is the
        covariate part of ``theta_``.  Has shape ``(0,)`` when no
        covariates were supplied at fit time.

        Raises
        ------
        NotFittedError
            If accessed before :meth:`fit`.
        NotImplementedError
            If the model was fitted with ``interacting=`` or ``scaling=``
            — see :attr:`sigma_`.
        """
        self._check_closed_form("coef_")
        beta_ctm = self._shift_transformation().beta
        return -self.sigma_ * beta_ctm


# ---------------------------------------------------------------------------
# Survreg — parametric survival (log-scale models)
# ---------------------------------------------------------------------------

SurvregDistribution = Literal["weibull", "lognormal", "loglogistic"]

_SURVREG_DIST_MAP: dict[str, str] = {
    "weibull": "min_extreme_value",
    "lognormal": "normal",
    "loglogistic": "logistic",
}


class Survreg(_SurvivalMixin):
    """Parametric survival model on the log-time scale (R ``tram::Survreg``).

    Fits a monotone transformation h(log t) such that h(log T | X) follows a
    standard distribution.  This is equivalent to fitting a TRAM on
    ``Y = log(T)`` — hence the name *Survreg*.  Supported distributions:

    * ``"weibull"``     — Weibull (minimum extreme value / reversed Gumbel link)
    * ``"lognormal"``   — Log-normal (standard normal link)
    * ``"loglogistic"`` — Log-logistic (standard logistic link)

    With covariates X the model is proportional (Weibull / log-logistic) or
    additive (log-normal) on the log-time scale.

    Pass ``interacting`` to fit a *non-proportional* (stratified or
    fully-interacting) model where the log-time transformation itself
    depends on the covariate via the tensor product
    ``h(t | x) = (a(log t) ⊗ b(x))ᵀ vec(Θ)`` — the analogue of R
    ``tram::Survreg(y | s ~ 1)``.  See ADR 0001 and
    :class:`~mltpy.basis.InteractionBasis` for the parameter-vector layout
    and the column-wise monotonicity strategy.

    Parameters
    ----------
    support:
        Closed interval ``(a, b)`` with ``0 < a < b`` on the *original*
        positive time scale (not log-scale).  Should bracket all observed
        survival times.
    distribution:
        Parametric family: ``"weibull"`` (default), ``"lognormal"``, or
        ``"loglogistic"``.
    order:
        Polynomial degree of the Bernstein basis on the log scale.  Defaults
        to 6.  Note that ``tram::Survreg`` itself fits a strictly affine
        (two-parameter) baseline on ``log(t)`` regardless of ``order``;
        ``order = 1`` on the mltpy side reproduces that parameterisation
        and is required for R parity comparisons.
    optimizer_config:
        Optimisation settings.  If ``None``, library defaults are used.
    interacting:
        Optional x-basis (:class:`~mltpy.basis.BernsteinBasis`,
        :class:`~mltpy.basis.OrdinalBasis`, or
        :class:`~mltpy.basis.OneHotBasis` for a categorical stratum).  When
        provided, the model is fit as
        ``ConditionalTransformationModel(InteractionBasis(LogBernsteinBasis(...),
        interacting))`` instead of the standard shift model, with
        ``theta_ = vec_C(Θ)`` and Θ exposed as :attr:`Theta_`.  Pass the
        interacting covariate as ``X`` to :meth:`fit`, :meth:`survival`, and
        :meth:`hazard` (``X_new`` for :meth:`predict`).  Only exact
        (uncensored) event times are supported on this path — although
        Survreg is mostly used with right-censored data, the interaction
        likelihood is exact-data only: pass times as an array, or a
        :class:`~mltpy.variables.CensoredData` without censored rows;
        censored rows raise ``NotImplementedError``.
    scaling:
        Optional scaling-design matrix of shape ``(n, q_s)`` mirroring
        R ``tram::Survreg(Surv(y, event) ~ x_d | x_s, ..., scale=~x_s)``.
        When supplied, the model becomes heteroskedastic on the log-time
        scale: ``h(log t | x) = h_0(log t) · exp(0.5 · x_s · γ) + x_d · β``.
        The fitted parameter vector gains a γ block exposed as
        :attr:`gamma_`, and the :meth:`survival`, :meth:`hazard`, and
        :meth:`predict` methods require ``X_scale`` / ``X_scale_new``.
        Sign-aligned with R (ADR 0002, Decision 5).  May be combined with
        ``interacting=`` (ADR 0003, issue #110) to fit
        ``F_Z⁻¹ F(t | x, x_s) = ([a(log t) ⊗ b(x)]ᵀ vec(Θ)) ·
        exp(0.5 · x_s · γ)``, the analogue of R
        ``tram::Survreg(y | x ~ 1 | x_s)`` (class ``stram``):
        ``theta_ = [vec_C(Θ) | γ]`` with Θ exposed as :attr:`Theta_` and γ
        as :attr:`gamma_`, and :meth:`fit` emits a ``UserWarning`` flagging
        the path as experimental.

    Raises
    ------
    ValueError
        If ``distribution`` is not one of the supported families,
        ``support`` is not a strictly positive interval, or ``interacting``
        is not a non-negative partition of unity (e.g. a
        :class:`~mltpy.basis.PolynomialBasis`), which the column-wise
        monotonicity constraint requires.
    NotImplementedError
        From :meth:`fit`, when ``interacting=`` is set and ``y`` is a
        :class:`~mltpy.variables.CensoredData` with censored rows — the
        interaction likelihood covers exact event times only.

    Examples
    --------
    >>> from mltpy.tram import Survreg
    >>> from mltpy.variables import CensoredData
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> t = rng.lognormal(mean=1.0, sigma=0.5, size=200)
    >>> status = rng.binomial(1, 0.7, size=200).astype(bool)
    >>> cd = CensoredData.right_censored(t, censored=~status)
    >>> model = Survreg(support=(t.min() * 0.9, t.max() * 1.1)).fit(cd)
    >>> surv = model.survival(t)

    Non-proportional Weibull model with a scaled baseline (exact times only):

    >>> from mltpy.basis import BernsteinBasis
    >>> x = rng.uniform(0.0, 1.0, size=200)
    >>> x_s = rng.normal(size=(200, 1))
    >>> model = Survreg(
    ...     support=(t.min() * 0.9, t.max() * 1.1),
    ...     order=1,
    ...     interacting=BernsteinBasis(order=1, support=(0.0, 1.0)),
    ...     scaling=x_s,
    ... )
    >>> model.fit(t, X=x)  # UserWarning: experimental path
    >>> model.Theta_.shape, model.gamma_.shape
    ((2, 2), (1,))
    >>> surv = model.survival(t, X=x, X_scale=x_s)
    """

    _negative: ClassVar[bool] = True  # tram::Survreg(negative = TRUE)

    def __init__(
        self,
        support: tuple[float, float],
        distribution: SurvregDistribution = "weibull",
        order: int = 6,
        optimizer_config: OptimizerConfig | None = None,
        interacting: BernsteinBasis | OrdinalBasis | OneHotBasis | None = None,
        scaling: NDArray[np.float64] | None = None,
    ) -> None:
        if distribution not in _SURVREG_DIST_MAP:
            raise ValueError(
                f"distribution={distribution!r} is not supported. "
                f"Valid options: {sorted(_SURVREG_DIST_MAP)}."
            )
        base_dist = cast(BaseDistribution, _SURVREG_DIST_MAP[distribution])
        log_basis = LogBernsteinBasis(order=order, support=support)
        # Non-proportional Survreg: θ = vec_C(Θ), or [vec_C(Θ) | γ] when scaled
        # (ADR 0003), with the log-time basis as the y-axis of the tensor
        # product.  The interaction likelihood is exact-data only, so
        # optimize() rejects genuinely censored rows.
        basis: LogBernsteinBasis | InteractionBasis = (
            log_basis
            if interacting is None
            else InteractionBasis(y_basis=log_basis, x_basis=interacting)
        )

        # Bypass MLT.__init__ and call ConditionalTransformationModel directly,
        # because MLT builds a BernsteinBasis internally.  We store _order/_support
        # for _TramModel.__repr__.
        ConditionalTransformationModel.__init__(
            self,
            basis=basis,  # type: ignore[arg-type]
            censoring=CensoringType.RIGHT,
            optimizer_config=optimizer_config,
            base_distribution=base_dist,
            scaling=scaling,
        )
        self._order = order
        self._support = support
        self._distribution = distribution


# ---------------------------------------------------------------------------
# Polr — proportional-odds ordinal regression
# ---------------------------------------------------------------------------


PolrDistribution = Literal["logistic", "normal", "min_extreme_value"]


class Polr(_TramBeta):
    """Proportional-odds ordinal regression (R ``tram::Polr``).

    For an ordered response ``Y ∈ {1, ..., K}`` and covariates ``x``, models

    .. math::

        P(Y \\leq k \\mid x) = F(\\theta_k + x^\\top \\beta),
        \\quad k = 1, \\ldots, K-1,

    where ``F`` is the CDF of the chosen base distribution and
    ``θ_1 ≤ ... ≤ θ_{K-1}`` are the cutpoints.  Internally implemented as a
    CTM with a degenerate :class:`~mltpy.basis.OrdinalBasis` plus the
    standard interval-censored likelihood path — the integer cut positions
    select the right ``θ_k`` per observation.

    .. note::
       **Sign convention.** mltpy parameterises ``h(y|x) = h(y) + x'β``, so
       the fitted ``β`` in :attr:`coef_` has the *opposite* sign of R's
       ``tram::Polr`` (which uses ``h(y) - x'β``).  :attr:`beta_` has R's
       sign: compare it with R output.

    Parameters
    ----------
    levels:
        Optional explicit ordered tuple of category labels.  When ``None``
        (default), levels are inferred at :meth:`fit` time from a pandas
        ordered ``Categorical`` (uses ``cat.categories``) or, failing that,
        from sorted unique values of ``y``.
    distribution:
        Base distribution / link.

        * ``"logistic"`` (default) — proportional-odds model (R default).
        * ``"normal"`` — ordered probit.
        * ``"min_extreme_value"`` — proportional-hazards / cloglog link.
    optimizer_config:
        Optimisation settings.  If ``None``, library defaults are used.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from mltpy import Polr
    >>> rng = np.random.default_rng(0)
    >>> y = pd.Categorical(
    ...     rng.choice(["low", "mid", "high"], size=200),
    ...     categories=["low", "mid", "high"],
    ...     ordered=True,
    ... )
    >>> X = rng.standard_normal((200, 2))
    >>> m = Polr().fit(y, X)
    >>> probs = m.predict_proba(X[:5])
    """

    _negative: ClassVar[bool] = True  # tram::Polr(negative = TRUE)

    def __init__(
        self,
        levels: Sequence[Any] | None = None,
        distribution: PolrDistribution = "logistic",
        optimizer_config: OptimizerConfig | None = None,
    ) -> None:
        # Validate distribution eagerly (fast-fail before fit()).
        _get_dist(distribution)
        self._levels_arg = tuple(levels) if levels is not None else None
        self._distribution: PolrDistribution = distribution
        self._user_optimizer_config = optimizer_config
        self._ordvar: OrderedVariable | None = None

        # Defer ConditionalTransformationModel.__init__ until fit() — basis
        # depends on K which is only known once y is observed.  Initialise
        # the public attributes that callers of __repr__ may read pre-fit.
        self.is_fitted_: bool = False
        self.theta_: NDArray[np.float64] | None = None
        self.result_ = None
        self.basis: OrdinalBasis | None = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def levels_(self) -> tuple[Any, ...]:
        """Ordered category labels resolved at fit time."""
        if self._ordvar is None:
            from mltpy.model import NotFittedError

            raise NotFittedError("Model has not been fitted yet. Call fit(y) first.")
        return self._ordvar.levels

    @property
    def K_(self) -> int:  # noqa: N802 — match standard ordinal-regression notation
        """Number of ordered levels."""
        return len(self.levels_)

    @property
    def cutpoints_(self) -> NDArray[np.float64]:
        """Estimated cutpoints ``θ_1, ..., θ_{K-1}``.

        The ``θ_b`` block of the shift layout: the ordinal basis has
        ``order + 1 = K − 1`` coefficients.
        """
        self._check_is_fitted()
        return self._shift_transformation().theta_b.copy()

    @property
    def coef_(self) -> NDArray[np.float64]:
        """Estimated regression coefficients ``β``.

        Length equals ``X.shape[1]`` from :meth:`fit`; empty array when
        no ``X`` was supplied.  mltpy's sign convention (``h + Xβ``) flips
        the sign relative to R ``tram::Polr`` (``h − Xβ``); :attr:`beta_`
        is ``-coef_``, with R's sign.
        """
        self._check_is_fitted()
        return self._shift_transformation().beta.copy()

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------

    def fit(  # type: ignore[override]
        self,
        y: Sequence[Any] | NDArray[Any],
        X: NDArray[np.float64] | None = None,
        weights: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
    ) -> Polr:
        """Fit the Polr model by maximum likelihood.

        Parameters
        ----------
        y:
            Ordered categorical response.  Accepts a pandas ordered
            ``Categorical``/``Series``, or any sequence of hashable labels
            (whose sorted unique values determine the level order).
        X:
            Optional covariate matrix of shape ``(n, q)``.
        weights:
            Optional non-negative per-observation weights of shape ``(n,)``.
        offset:
            Optional fixed linear predictor offset of shape ``(n,)``.
        """
        ordvar, cd = OrderedVariable.from_labels(y, self._levels_arg)
        basis = OrdinalBasis(K=ordvar.K)

        ConditionalTransformationModel.__init__(
            self,
            basis=basis,  # type: ignore[arg-type]
            censoring=CensoringType.INTERVAL,
            optimizer_config=self._user_optimizer_config,
            base_distribution=self._distribution,
        )
        self._ordvar = ordvar
        super().fit(cd, X=X, weights=weights, offset=offset)
        return self

    def score(  # type: ignore[override]
        self,
        y: Sequence[Any] | NDArray[Any],
        X: NDArray[np.float64] | None = None,
        weights: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
    ) -> float:
        """Log-likelihood of ordinal labels at the fitted parameters.

        Higher is better; this is not the negative log-likelihood.

        Parameters
        ----------
        y:
            Ordered categorical response, in any form :meth:`fit` accepts:
            a pandas ordered ``Categorical``/``Series`` or a sequence of
            hashable labels.  Labels are encoded against the fitted
            :attr:`levels_`, never re-inferred from ``y``; a pandas
            ``Categorical`` is matched by label value, whatever its
            categories.
        X:
            Optional covariate matrix of shape ``(n, q)``.  Must be supplied
            iff the model was fitted with covariates.
        weights:
            Optional non-negative per-observation weights of shape ``(n,)``.
        offset:
            Optional fixed linear predictor offset of shape ``(n,)``.

        Returns
        -------
        float
            The weighted sum of observation log-likelihoods.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``y`` holds a label that is not among the fitted levels, if
            ``y`` is empty, or if ``X``, ``weights`` or ``offset`` do not
            match ``y`` in length.

        Notes
        -----
        An observation of level ``k`` contributes

        .. math::

            \\ell_i = w_i \\log\\bigl(F(\\theta_k + x_i^\\top\\beta + o_i)
            - F(\\theta_{k-1} + x_i^\\top\\beta + o_i)\\bigr),

        with ``θ_0 = −∞`` and ``θ_K = +∞``, evaluated in log space as in
        :meth:`fit`.  On the training data, with the same weights and
        offset, this is the fitted log-likelihood (R ``logLik(<Polr>)``);
        on new data it is R ``logLik(<Polr>, newdata = nd, w = w)``.

        Examples
        --------
        >>> import numpy as np
        >>> from mltpy import Polr
        >>> rng = np.random.default_rng(0)
        >>> y = rng.choice(["low", "mid", "high"], size=100)
        >>> X = rng.standard_normal((100, 1))
        >>> m = Polr(levels=["low", "mid", "high"]).fit(y, X)
        >>> bool(np.isclose(m.score(y, X), m.result_.log_likelihood))
        True
        """
        self._check_is_fitted()
        levels = self.levels_
        try:
            _, cd = OrderedVariable.from_labels(y, levels)
        except ValueError as exc:
            raise ValueError(
                f"y must hold only the fitted levels {levels!r}; {exc}"
            ) from exc
        return super().score(cd, X=X, weights=weights, offset=offset)

    def predict(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> NDArray[np.float64]:
        """Disabled for ``Polr`` — use :meth:`predict_proba` or :meth:`predict_class`.

        Continuous CDF/density predictions are not meaningful for an ordinal
        response.
        """
        raise NotImplementedError(
            "Polr does not support predict(); use predict_proba(X) for level "
            "probabilities or predict_class(X) for the modal class."
        )

    def predict_proba(
        self,
        X: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute per-row level probabilities ``P(Y = level_k | x)``.

        Parameters
        ----------
        X:
            Covariate matrix of shape ``(m, q)``; a 1-D array is one column.
            Required exactly when the model was fitted with covariates.
        offset:
            Optional 1-D, finite offset of shape ``(m,)`` added to the
            linear predictor.  A single row of ``X`` or ``offset``
            broadcasts against the other.

        Returns
        -------
        NDArray of shape ``(m, K)``; ``m = 1`` when neither ``X`` nor
        ``offset`` is given.  Rows sum to 1.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``X`` is omitted on a fit with covariates, given on a fit
            without them or with the wrong column count, if ``offset`` is
            not 1-D and finite, or if their row counts differ and neither
            is 1.
        """
        self._check_is_fitted()
        t = self._shift_transformation()
        # Per-row ``x_iᵀβ + o_i``; the shift layout has no scaling (s = 1).
        _, xbeta = t.row_terms(X, None, offset)

        # Linear predictors at each cutpoint, shape (m, K-1).
        m = xbeta.shape[0]
        eta = t.theta_b[None, :] + xbeta[:, None]
        dist = _get_dist(self._distribution)
        # Evaluate tails and interior levels on the same log-probability route
        # as the ordinal likelihood, retaining representable upper-tail mass.
        bounds = np.concatenate(
            [np.full((m, 1), -np.inf), eta, np.full((m, 1), np.inf)], axis=1
        )
        return np.exp(_log_diff_ndtr(bounds[:, :-1], bounds[:, 1:], dist))

    def predict_class(
        self,
        X: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
    ) -> NDArray[Any]:
        """Predict the modal level (argmax over ``predict_proba``).

        Returns the original level labels (decoded back from internal codes).
        """
        probs = self.predict_proba(X=X, offset=offset)
        codes = np.argmax(probs, axis=1) + 1
        if self._ordvar is None:
            raise RuntimeError("Unexpected None _ordvar for fitted model")
        return self._ordvar.decode(codes.astype(np.intp))

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Multi-line summary with cutpoints and a Wald table for ``β``."""
        if not self.is_fitted_ or self._ordvar is None or self.theta_ is None:
            return f"Polr(distribution={self._distribution!r}, fitted=False)"
        t = self._shift_transformation()
        K = self._ordvar.K
        lines = [
            "Model:        Polr",
            f"Distribution: {self._distribution}",
            f"Levels:       {list(self._ordvar.levels)}",
            "Fitted:       Yes",
        ]
        if self.result_ is not None:
            lines += [
                f"Log-lik:      {self.result_.log_likelihood:.4f}",
                f"AIC:          {self.aic():.4f}",
                f"BIC:          {self.bic():.4f}",
                f"Converged:    {'Yes' if self.result_.converged else 'No'}",
            ]
        cuts = t.theta_b
        cut_names = [
            f"{self._ordvar.levels[i]}|{self._ordvar.levels[i + 1]}"
            for i in range(K - 1)
        ]
        cut_lines = ["", "Cutpoints:"]
        cut_width = max(len(n) for n in cut_names)
        for name, val in zip(cut_names, cuts):
            cut_lines.append(f"  {name:<{cut_width}}  {val:>10.4f}")
        lines += cut_lines

        beta = t.beta
        if beta.size:
            try:
                se = standard_errors(self._vcov("active"))
                names = self.feature_names_in_ or [
                    f"X{j + 1}" for j in range(beta.size)
                ]
                lines += ["", "Coefficients (note: mltpy sign — negate for R):"]
                lines.append(_format_wald_table(names, beta, se[t.p :]))
            except RuntimeError:
                lines += [
                    "",
                    "  [Standard errors not available: Hessian matrix is singular.]",
                ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        if self.is_fitted_ and self.result_ is not None and self._ordvar is not None:
            return (
                f"Polr(distribution={self._distribution!r}, "
                f"K={self._ordvar.K}, fitted=True, "
                f"ll={self.result_.log_likelihood:.2f})"
            )
        return f"Polr(distribution={self._distribution!r}, fitted=False)"
