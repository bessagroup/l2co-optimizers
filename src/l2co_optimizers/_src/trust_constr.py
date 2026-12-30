"""
scipy's trust-constr, ported to JAX and stepped one evaluation at a time
(ADR 0013).

On a task without a box, ``minimize(method="trust-constr")`` is
Byrd--Omojokun trust-region SQP with no constraints: a dense BFGS (or
exact) Hessian model, a trust region solved by projected conjugate
gradients, and scipy's ratio test and radius rules. This module
reproduces that loop as a fixed-shape JAX state machine, so
``"trustconstr"`` can sit in a switching menu. It replaces ADR 0003's
whole-run driver under the same name and hash on unbounded tasks; a task
with a box still runs scipy's interior-point method on that driver.

The port follows scipy rule for rule; a numpy twin in the tests matches
scipy bitwise. The JAX port differs from scipy only in the order it sums
floating-point products, which ill-conditioned and nonconvex problems
amplify (ADR 0013).

One transform backs both construction paths, as for the stepped scipy
entries (ADR 0011): :func:`trustconstr_transform` is an optax transform
whose ``params`` is always the point it evaluates next, and
:func:`trustconstr_update` wraps it in a gradient ``UpdateClass``.

Rules worth knowing:

* **scipy caches its last evaluation.** When a trial step proposes
  exactly the point evaluated last, scipy answers it from the cache: no
  evaluation, no BFGS update. Such iterations run inside one ``update``.
* **BFGS is updated after every evaluation**, a rejected trial included,
  with the difference to the point evaluated before it.
* **The exact Hessian is one evaluation.** scipy asks for it at the
  starting point and at each accepted point. The transform then returns
  a zero step: the loop evaluates that point again, billed and recorded
  as one evaluation, and ``update`` takes the Hessian there.
* **A run lasts its whole budget.** Once the trust radius falls below
  ``xtol``, every step re-evaluates the last accepted point, as scipy's
  result. A non-finite proposal ends the run at the best point
  evaluated, re-evaluated to the budget. A NaN loss is passed to the
  method and never becomes the best.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

from typing import Any

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax import lax
from jax.flatten_util import ravel_pytree
from jax.tree_util import Partial
from jaxtyping import Array, Bool, Float, PyTree

# Local
from l2co_optimizers._src.core.secant_pairs import (
    warm_secant_pairs,
    with_newest_pair,
)
from l2co_optimizers._src.core.state_transfer import (
    TransferBundle,
    warm_inverse_curvature,
    warm_sigma_present,
)
from l2co_optimizers._src.core.typing import LossFunction, StopFunction
from l2co_optimizers._src.core.update_class import UpdateClass
from l2co_optimizers._src.exact_hessian import (
    HessianFn,
    checked_hessian,
)
from l2co_optimizers._src.exact_hessian import (
    parts_hessian_fn as _parts_hessian_fn,
)
from l2co_optimizers._src.scipy_implementations import (
    _TRUSTCONSTR_XTOL,
    _loss_at,
    _trustconstr_whole_run_update,
)
from l2co_optimizers._src.scipy_stepped import _stepped_update

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

#: The registry names this module provides, normalized.
TRUST_CONSTR_OPTIMIZERS: frozenset[str] = frozenset({"trustconstr"})

#: Hessian modes: scipy's dense BFGS approximation, or the exact one.
_HESSIANS = ("bfgs", "exact")

#: scipy's constants (``equality_constrained_sqp`` and
#: ``projected_cg``), named as there.
_SUFFICIENT_REDUCTION_RATIO = 1e-8
_LARGE_REDUCTION_RATIO = 0.9
_INTERMEDIARY_REDUCTION_RATIO = 0.3
_LARGE_FACTOR = 7.0
_INTERMEDIARY_FACTOR = 2.0
_PENALTY_FACTOR = 0.3
_PENALTY_EPS = 1e-16  # scipy floors the constraint reduction here
_CG_TOL_FLOOR = 1e-25
_BFGS_MIN_CURVATURE = 1e-8


#                                                                     State
# =============================================================================


class TrustConstrState(eqx.Module):
    """State of the stepped trust-constr port.

    Attributes
    ----------
    x : Float[Array, " n"]
        The point evaluated next.
    x_prev : Float[Array, " n"]
        The point evaluated before it; equal to ``x`` before the first
        step, on a Hessian step and while the run idles.
    xa, fa, ga : Array
        The accepted iterate, its loss and gradient.
    B : Float[Array, "n n"]
        The BFGS matrix, or the exact Hessian at ``xa``.
    first : Bool[Array, ""]
        BFGS's automatic initial scaling is still to be applied.
    xe, fe, ge : Array
        The point evaluated last, its loss and gradient: scipy's cache.
    radius, penalty, prev_penalty : Float[Array, ""]
        Trust radius, merit penalty, and the penalty before the pending
        trial raised it.
    d, pred : Array
        The pending trial step and its predicted reduction.
    best_x, best_f : Array
        The best point evaluated so far, by loss, and that loss.
    started : Bool[Array, ""]
        The starting point has been evaluated.
    want_hess : Bool[Array, ""]
        The next step is a Hessian evaluation at ``x`` (exact only).
    done : Bool[Array, ""]
        The method has stopped; ``x`` is re-evaluated from now on.
    """

    x: Float[Array, " n"]
    x_prev: Float[Array, " n"]
    xa: Float[Array, " n"]
    fa: Float[Array, ""]
    ga: Float[Array, " n"]
    B: Float[Array, "n n"]
    first: Bool[Array, ""]
    xe: Float[Array, " n"]
    fe: Float[Array, ""]
    ge: Float[Array, " n"]
    radius: Float[Array, ""]
    penalty: Float[Array, ""]
    prev_penalty: Float[Array, ""]
    d: Float[Array, " n"]
    pred: Float[Array, ""]
    best_x: Float[Array, " n"]
    best_f: Float[Array, ""]
    started: Bool[Array, ""]
    want_hess: Bool[Array, ""]
    done: Bool[Array, ""]


def _init_state(x0: Array, initial_tr_radius: float, exact: bool):
    n = x0.shape[0]
    dtype = x0.dtype
    zero = jnp.zeros((), dtype)
    one = jnp.ones((), dtype)
    false = jnp.array(False)
    return TrustConstrState(
        x=x0,
        x_prev=x0,
        xa=x0,
        fa=zero,
        ga=jnp.zeros_like(x0),
        B=jnp.eye(n, dtype=dtype),
        first=jnp.array(not exact),
        xe=x0,
        fe=zero,
        ge=jnp.zeros_like(x0),
        radius=jnp.asarray(initial_tr_radius, dtype),
        penalty=one,
        prev_penalty=one,
        d=jnp.zeros_like(x0),
        pred=zero,
        best_x=x0,
        best_f=jnp.asarray(jnp.inf, dtype),
        started=false,
        want_hess=false,
        done=false,
    )


#                                                       The method, in JAX
# =============================================================================


def _norm(v: Array) -> Array:
    return jnp.sqrt(jnp.dot(v, v))


def _sphere_intersection(z, d, r, entire_line: bool):
    """scipy's ``sphere_intersections``: the far root and whether it hits.

    The roots are scipy's sign-safe pair; with ``entire_line`` False the
    segment ``z + t d``, ``t`` in [0, 1], is clipped to the sphere.
    """
    a = jnp.dot(d, d)
    b = 2 * jnp.dot(z, d)
    c = jnp.dot(z, z) - r**2
    disc = b * b - 4 * a * c
    sq = jnp.sqrt(jnp.maximum(disc, 0.0))
    aux = b + jnp.copysign(sq, b)
    safe_a = jnp.where(a == 0, 1.0, a)
    safe_aux = jnp.where(aux == 0, 1.0, aux)
    t1, t2 = -aux / (2 * safe_a), -2 * c / safe_aux
    ta, tb = jnp.minimum(t1, t2), jnp.maximum(t1, t2)
    ok = (_norm(d) != 0) & (disc >= 0)
    if entire_line:
        return jnp.where(ok, tb, 0.0), ok
    ok = ok & ~((tb < 0) | (ta > 1))
    return jnp.where(ok, jnp.minimum(1.0, tb), 0.0), ok


def _projected_cg(B: Array, c: Array, radius: Array) -> Array:
    """scipy's ``projected_cg`` with no constraints: at most ``n`` steps."""
    n = c.shape[0]
    x = jnp.zeros_like(c)
    r = c
    p = -r
    H_p = B @ p
    rt_g = _norm(r) ** 2
    tol = jnp.maximum(
        jnp.minimum(0.01 * jnp.sqrt(rt_g), 0.1 * rt_g), _CG_TOL_FLOOR
    )

    def cond(carry):
        i, *_, stop = carry
        return (i < n) & ~stop

    def body(carry):
        i, x, r, p, H_p, rt_g, _ = carry
        converged = rt_g < tol
        pHp = jnp.dot(H_p, p)
        negative = ~converged & (pHp <= 0)
        t_neg, ok_neg = _sphere_intersection(x, p, radius, True)
        alpha = rt_g / jnp.where(pHp == 0, 1.0, pHp)
        x_next = x + alpha * p
        hits = ~converged & ~negative & (_norm(x_next) >= radius)
        t_hit, ok_hit = _sphere_intersection(x, alpha * p, radius, False)
        x_neg = jnp.where(ok_neg, x + t_neg * p, x)
        x_hit = jnp.where(ok_hit, x + t_hit * alpha * p, x)
        r_next = r + alpha * H_p
        rt_next = _norm(r_next) ** 2
        p_next = -r_next + (rt_next / rt_g) * p
        go_on = ~converged & ~negative & ~hits
        x_out = jnp.where(
            negative,
            x_neg,
            jnp.where(hits, x_hit, jnp.where(go_on, x_next, x)),
        )

        def keep(new, old):
            return jnp.where(go_on, new, old)

        return (
            i + 1,
            x_out,
            keep(r_next, r),
            keep(p_next, p),
            keep(B @ p_next, H_p),
            keep(rt_next, rt_g),
            ~go_on,
        )

    out = lax.while_loop(cond, body, (0, x, r, p, H_p, rt_g, jnp.array(False)))
    return out[1]


def _auto_scale(s: Array, y: Array) -> Array:
    """BFGS's ``init_scale="auto"`` factor, ``y.y / |y.s|``."""
    s2, y2, ys = jnp.dot(s, s), jnp.dot(y, y), jnp.abs(jnp.dot(y, s))
    bad = (ys == 0.0) | (y2 == 0) | (s2 == 0)
    return jnp.where(bad, 1.0, y2 / jnp.where(bad, 1.0, ys))


def _bfgs(st: TrustConstrState, s: Array, y: Array) -> TrustConstrState:
    """scipy's ``BFGS(exception_strategy="skip_update")`` update."""
    n = s.shape[0]
    active = ~jnp.all(s == 0.0) & ~jnp.all(y == 0.0)
    B = jnp.where(active & st.first, st.B * _auto_scale(s, y), st.B)
    first = st.first & ~active
    sy = jnp.dot(s, y)
    Bs = B @ s
    sBs = jnp.dot(Bs, s)
    reinit = sBs <= 0.0
    B = jnp.where(reinit, _auto_scale(s, y) * jnp.eye(n, dtype=B.dtype), B)
    Bs = jnp.where(reinit, B @ s, Bs)
    sBs = jnp.where(reinit, jnp.dot(Bs, s), sBs)
    update = active & ~(sy <= _BFGS_MIN_CURVATURE * sBs)
    B_new = B + jnp.outer(y, y) * (1.0 / sy)
    B_new = B_new + jnp.outer(Bs, Bs) * (-1.0 / sBs)
    B = jnp.where(update, B_new, jnp.where(active, B, st.B))
    return eqx.tree_at(lambda s_: (s_.B, s_.first), st, (B, first))


def warm_seed(st: PyTree, bundle: TransferBundle) -> PyTree:
    """Seed trust-constr's Hessian and trust radius under ``warm``.

    On a jump, ``B`` becomes ``I / h0``
    (:func:`~l2co_optimizers._src.core.state_transfer.warm_inverse_curvature`),
    then one BFGS update with each step pair of the bundle, oldest first
    (:func:`~l2co_optimizers._src.core.secant_pairs.warm_secant_pairs`,
    ADR 0017), and ``first`` clears so that scipy's ``init_scale="auto"``
    does not rescale it on the next update. With a usable sigma the trust
    radius becomes ``sigma * sqrt(n)``: the first step has RMS length sigma at
    most. A state of the whole-run scipy variant (a box, or an exact
    Hessian on a ``pass_rng`` loss) is returned unchanged (ADR 0016).

    Parameters
    ----------
    st : PyTree
        The receiver's state.
    bundle : TransferBundle
        A sanitized bundle.

    Returns
    -------
    PyTree
        The seeded state.
    """
    if not isinstance(st, TrustConstrState):
        return st
    jumping = jnp.asarray(bundle.moves_iterate)
    n = st.B.shape[0]
    h0, h_ok = warm_inverse_curvature(with_newest_pair(bundle))
    limit = max(bundle.archive_f.shape[0], 1)
    pairs = warm_secant_pairs(bundle, limit)

    def update(B, pair):
        use, s, y = pair
        s = jnp.where(use, s, 1.0)
        y = jnp.where(use, y, 1.0)
        Bs = B @ s
        new = (
            B
            + jnp.outer(y, y) / jnp.dot(s, y)
            - jnp.outer(Bs, Bs) / jnp.dot(s, Bs)
        )
        return jnp.where(use & jnp.all(jnp.isfinite(new)), new, B), None

    B, _ = lax.scan(
        update,
        jnp.eye(n) / h0,
        (jnp.arange(limit) < pairs.count, pairs.s, pairs.y),
    )
    apply = jumping & h_ok & jnp.all(jnp.isfinite(B))
    sigma_ok = jumping & warm_sigma_present(bundle)
    radius = jnp.sqrt(jnp.asarray(n, dtype=st.radius.dtype)) * bundle.sigma
    return eqx.tree_at(
        lambda s_: (s_.B, s_.first, s_.radius),
        st,
        (
            jnp.where(apply, B, st.B).astype(st.B.dtype),
            jnp.where(apply, False, st.first),
            jnp.where(sigma_ok, radius, st.radius).astype(st.radius.dtype),
        ),
    )


def _judge(
    st: TrustConstrState, x_new: Array, f_new: Array, g_new: Array
) -> tuple[TrustConstrState, Array]:
    """The ratio test and radius update for the pending trial.

    Returns the new state and whether the trial was accepted.
    """
    ratio = (st.fa - f_new) / st.pred
    dn = _norm(st.d)
    reduced = (1 - _SUFFICIENT_REDUCTION_RATIO) / (1 - ratio) * dn
    shrunk = jnp.where(
        reduced >= 0.5 * st.radius,
        st.radius * 0.5,
        jnp.where(reduced >= 0.1 * st.radius, reduced, st.radius * 0.1),
    )
    radius = jnp.where(
        ratio >= _LARGE_REDUCTION_RATIO,
        jnp.maximum(_LARGE_FACTOR * dn, st.radius),
        jnp.where(
            ratio >= _INTERMEDIARY_REDUCTION_RATIO,
            jnp.maximum(_INTERMEDIARY_FACTOR * dn, st.radius),
            jnp.where(ratio < _SUFFICIENT_REDUCTION_RATIO, shrunk, st.radius),
        ),
    )
    accepted = ratio >= _SUFFICIENT_REDUCTION_RATIO
    st = eqx.tree_at(
        lambda s: (s.radius, s.xa, s.fa, s.ga, s.penalty),
        st,
        (
            radius,
            jnp.where(accepted, x_new, st.xa),
            jnp.where(accepted, f_new, st.fa),
            jnp.where(accepted, g_new, st.ga),
            jnp.where(accepted, st.penalty, st.prev_penalty),
        ),
    )
    return st, accepted


def _propose(st: TrustConstrState) -> TrustConstrState:
    """One trial step from the accepted iterate; sets ``d`` and ``pred``."""
    # scipy's tangential radius, sqrt(r**2 - |normal step|**2), with a
    # zero normal step; written out so the rounding is scipy's.
    radius_t = jnp.sqrt(st.radius**2 - 0.0**2)
    d = _projected_cg(st.B, st.ga, radius_t)
    qm = 0.5 * jnp.dot(st.B @ d, d) + jnp.dot(st.ga, d)
    penalty = jnp.where(
        qm > 0,
        jnp.maximum(st.penalty, qm / ((1 - _PENALTY_FACTOR) * _PENALTY_EPS)),
        st.penalty,
    )
    return eqx.tree_at(
        lambda s: (s.prev_penalty, s.penalty, s.d, s.pred),
        st,
        (st.penalty, penalty, d, -qm + penalty * _PENALTY_EPS),
    )


def _select(pred: Array, a: PyTree, b: PyTree) -> PyTree:
    return jax.tree.map(lambda u, v: jnp.where(pred, u, v), a, b)


def _advance(st: TrustConstrState, exact: bool) -> TrustConstrState:
    """Run scipy's iterations until one needs a new evaluation.

    Iterations whose trial is the cached point evaluate nothing. With an
    exact Hessian, an accepted cached trial asks for the Hessian there.
    The loop ends with ``x`` set to the next point to evaluate.
    """

    def cond(carry):
        return carry[1]

    def body(carry):
        st, _ = carry
        stop = st.radius < _TRUSTCONSTR_XTOL
        trial = _propose(st)
        x_trial = trial.xa + trial.d
        cached = jnp.all(x_trial == st.xe)
        judged, accepted = _judge(trial, x_trial, st.fe, st.ge)
        # A cached trial whose ratio is NaN leaves the ratio test
        # undecided: the radius and the iterate stay, so the next pass
        # would propose this same trial and loop here forever. Its loss
        # can be NaN (l2co-optimizers#80), or its predicted reduction can
        # be: a Hessian that is not finite at the iterate makes even a
        # zero step's model value ``inf * 0``. scipy's whole run stalls
        # there and idles at the best point, so the port does too, as for
        # any failure.
        ratio = (trial.fa - st.fe) / trial.pred
        undecided = cached & (~jnp.isfinite(st.fe) | jnp.isnan(ratio))
        if exact:
            # An accepted cached trial: its Hessian is the next step.
            judged = eqx.tree_at(
                lambda s: (s.x, s.want_hess),
                judged,
                (jnp.where(accepted, x_trial, judged.x), accepted),
            )
            again = cached & ~accepted
        else:
            again = cached
        failed = ~jnp.all(jnp.isfinite(x_trial))
        stopped = eqx.tree_at(
            lambda s: (s.x, s.done), st, (st.xa, jnp.array(True))
        )
        crashed = eqx.tree_at(
            lambda s: (s.x, s.done), st, (st.best_x, jnp.array(True))
        )
        proposed = eqx.tree_at(lambda s: s.x, trial, x_trial)
        nxt = _select(
            stop,
            stopped,
            _select(
                undecided,
                crashed,
                _select(cached, judged, _select(failed, crashed, proposed)),
            ),
        )
        return nxt, ~stop & ~undecided & again

    st, _ = lax.while_loop(cond, body, (st, jnp.array(True)))
    return st


def _tell(
    st: TrustConstrState,
    f: Array,
    g: Array,
    hessian_fn: HessianFn | None,
) -> TrustConstrState:
    """Take the loss and gradient at ``st.x``; set the next ``x``."""
    exact = hessian_fn is not None
    x = st.x
    better = jnp.isfinite(f) & (f < st.best_f)
    st = eqx.tree_at(
        lambda s: (s.best_x, s.best_f, s.x_prev),
        st,
        (jnp.where(better, x, st.best_x), jnp.where(better, f, st.best_f), x),
    )

    def hessian_step(st):
        # The point is re-evaluated only to bill the Hessian taken there.
        B = hessian_fn(x).astype(st.B.dtype)
        st = eqx.tree_at(
            lambda s: (s.B, s.want_hess), st, (B, jnp.array(False))
        )
        return _advance(st, exact)

    def first_step(st):
        st = eqx.tree_at(
            lambda s: (s.started, s.xa, s.fa, s.ga, s.xe, s.fe, s.ge),
            st,
            (jnp.array(True), x, f, g, x, f, g),
        )
        if exact:
            return eqx.tree_at(lambda s: s.want_hess, st, jnp.array(True))
        return _advance(st, exact)

    def trial_step(st):
        if not exact:
            st = _bfgs(st, x - st.xe, g - st.ge)
        st, accepted = _judge(st, x, f, g)
        st = eqx.tree_at(lambda s: (s.xe, s.fe, s.ge), st, (x, f, g))
        if exact:
            return lax.cond(
                accepted,
                lambda s: eqx.tree_at(
                    lambda s_: s_.want_hess, s, jnp.array(True)
                ),
                lambda s: _advance(s, exact),
                st,
            )
        return _advance(st, exact)

    def live(st):
        if exact:
            return lax.cond(
                st.want_hess,
                hessian_step,
                lambda s: lax.cond(s.started, trial_step, first_step, s),
                st,
            )
        return lax.cond(st.started, trial_step, first_step, st)

    return lax.cond(st.done, lambda s: s, live, st)


#                                                               Transform
# =============================================================================


def trustconstr_transform(
    initial_tr_radius: float = 1.0,
    initial_barrier_parameter: float = 0.1,
    initial_barrier_tolerance: float = 0.1,
    hessian: str = "bfgs",
    hessian_fn: HessianFn | None = None,
) -> optax.GradientTransformationExtraArgs:
    """trust-constr without constraints as a stepped optax transform.

    Parameters
    ----------
    initial_tr_radius : float, optional
        Initial trust-region radius; scipy's default ``1.0``.
    initial_barrier_parameter, initial_barrier_tolerance : float, optional
        Accepted for the registry's signature; the barrier is used only
        with a box, which this transform does not take.
    hessian : str, optional
        ``"bfgs"`` (default) or ``"exact"``.
    hessian_fn : callable or None, optional
        ``hessian_fn(x)``, the exact Hessian at a flat point. Needed with
        ``"exact"`` unless every ``update`` passes ``hessian_fn=``.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        ``init(params)`` and ``update(grads, state, params, *, value,
        hessian_fn=None)``, where ``grads`` and ``value`` are the
        gradient and loss at ``state.x``. An ``update`` ``hessian_fn``
        takes precedence over the one given here.

    Raises
    ------
    ValueError
        If ``hessian`` is unknown or ``initial_tr_radius`` is not
        positive.
    """
    del initial_barrier_parameter, initial_barrier_tolerance
    if hessian not in _HESSIANS:
        raise ValueError(
            f"Unknown trustconstr hessian {hessian!r}; expected 'bfgs' or "
            "'exact'."
        )
    if not initial_tr_radius > 0:
        raise ValueError(
            f"trustconstr needs initial_tr_radius > 0, got "
            f"{initial_tr_radius}."
        )
    exact = hessian == "exact"
    default_hessian_fn = hessian_fn

    def init_fn(params: PyTree) -> TrustConstrState:
        flat, _ = ravel_pytree(params)
        return _init_state(flat, initial_tr_radius, exact)

    def update_fn(
        updates: PyTree,
        state: TrustConstrState,
        params: PyTree | None = None,
        *,
        value: Float[Array, ""] | None = None,
        hessian_fn: HessianFn | None = None,
        **extra_args: Any,
    ) -> tuple[PyTree, TrustConstrState]:
        del extra_args
        if value is None or params is None:
            raise ValueError(
                "trustconstr unpacked into parts needs the loss at params: "
                "call update(grads, state, params, value=loss) (ADR 0011). "
                "A consumer that does not forward value= cannot host it."
            )
        hess = hessian_fn if hessian_fn is not None else default_hessian_fn
        if exact and hess is None:
            raise ValueError(
                "trustconstr with hessian='exact' needs a hessian_fn, at "
                "construction or on update."
            )
        grad, _ = ravel_pytree(updates)
        dtype = state.x.dtype
        f = jnp.asarray(value, dtype)
        state = _tell(state, f, grad.astype(dtype), hess if exact else None)
        flat_params, unravel = ravel_pytree(params)
        step = unravel(state.x.astype(flat_params.dtype) - flat_params)
        return step, state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def parts_hessian_fn(
    model: PyTree, loss_fn: LossFunction, pass_rng: bool
) -> HessianFn:
    """The exact Hessian for the parts path (see ``exact_hessian``)."""
    return _parts_hessian_fn(
        model, loss_fn, pass_rng, name="trustconstr", adr="ADR 0013"
    )


#                                                                 Factory
# =============================================================================


def _has_box(bounded: tuple[float | None, float | None]) -> bool:
    return any(b is not None for b in bounded)


def trustconstr_update(
    *,
    model: PyTree,
    loss_fn: LossFunction,
    pass_rng: bool,
    opt_hash: int,
    bounded: tuple[float | None, float | None] | None = (None, None),
    stop_fn: StopFunction | None = None,
    initial_tr_radius: float = 1.0,
    initial_barrier_parameter: float = 0.1,
    initial_barrier_tolerance: float = 0.1,
    hessian: str = "bfgs",
) -> UpdateClass:
    """Construct the ``UpdateClass`` behind ``optimizer="trustconstr"``.

    ``scipy.optimize.minimize(method="trust-constr")`` with scipy's dense
    BFGS Hessian approximation, or with ``hessian="exact"`` the loss's
    exact Hessian (ADR 0007). Without a box it is Byrd--Omojokun
    trust-region SQP with no constraints, a quasi-Newton trust region
    solved by projected conjugate gradients, run by the JAX port
    (:func:`trustconstr_transform`, ADR 0013): one evaluation per step,
    so it can sit in a switching menu and honours a ``stop_fn``. With a
    box it is scipy's trust-region interior-point method, run whole on
    ADR 0003's driver; the box is ``keep_feasible``.

    Parameters
    ----------
    model : PyTree
        Model whose inexact-array leaves are optimized; the rest is
        recombined as static structure.
    loss_fn : LossFunction
        ``loss_fn(model, **sample)`` -- or ``loss_fn(model, key=key,
        **sample)`` when ``pass_rng`` -- returning a scalar loss.
    pass_rng : bool
        Whether ``loss_fn`` takes a ``key`` keyword (a stochastic loss).
    opt_hash : int
        Stable hash stamped into ``OptHistory.update_step``.
    bounded : tuple[float | None, float | None] or None, optional
        Box. Without one the JAX port runs; with one, scipy's
        interior-point method on the whole-run driver. A stochastic loss
        (``pass_rng``) with ``hessian="exact"`` also runs on that driver,
        which takes each Hessian on its point's own sample.
    stop_fn : StopFunction or None, optional
        Stopping function; ``None`` never stops. Refused with a box.
    initial_tr_radius : float, optional
        Initial trust-region radius; scipy's default ``1.0``.
    initial_barrier_parameter, initial_barrier_tolerance : float, optional
        The interior-point method's initial barrier parameter and
        subproblem tolerance; scipy's defaults ``0.1``. Used only with a
        box.
    hessian : str, optional
        ``"bfgs"`` (default) or ``"exact"``: ``jax.hessian`` of the loss,
        each one a recorded, billed evaluation.

    Returns
    -------
    UpdateClass
        Without a box, a gradient ``UpdateClass`` with population size
        one; with one, a ``ScipyUpdateClass``.

    Raises
    ------
    ValueError
        If ``hessian`` is unknown, or ``stop_fn`` is given with a box.
    """
    bounded = (None, None) if bounded is None else tuple(bounded)
    # scipy's driver takes each Hessian on the sample its point was
    # evaluated with (ADR 0007); the port's Hessian step draws the next
    # one, so a stochastic loss keeps the driver.
    if _has_box(bounded) or (hessian == "exact" and pass_rng):
        return _trustconstr_whole_run_update(
            model=model,
            loss_fn=loss_fn,
            pass_rng=pass_rng,
            opt_hash=opt_hash,
            bounded=bounded,
            stop_fn=stop_fn,
            initial_tr_radius=initial_tr_radius,
            initial_barrier_parameter=initial_barrier_parameter,
            initial_barrier_tolerance=initial_barrier_tolerance,
            hessian=hessian,
        )
    transform = trustconstr_transform(
        initial_tr_radius=initial_tr_radius,
        initial_barrier_parameter=initial_barrier_parameter,
        initial_barrier_tolerance=initial_barrier_tolerance,
        hessian=hessian,
    )
    hessian_at = None
    if hessian == "exact":
        hessian_at = checked_hessian(
            _loss_at(model, loss_fn, pass_rng, bounded)
        )
    return _stepped_update(
        "trustconstr",
        transform,
        model=model,
        loss_fn=loss_fn,
        pass_rng=pass_rng,
        opt_hash=opt_hash,
        bounded=bounded,
        stop_fn=stop_fn,
        hessian_at=hessian_at,
    )


trust_constr_mapping = {"trustconstr": Partial(trustconstr_update)}
