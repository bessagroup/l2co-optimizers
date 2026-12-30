"""
IPOPT, ported to JAX and stepped one evaluation at a time (ADR 0014).

On a task without a box or constraints, IPOPT 3.14 (as casadi bundles it,
with the options ``ipopt.py`` passes) reduces to a short loop: objective
scaling at the start, a quasi-Newton (limited-memory BFGS) or exact
Newton direction with IPOPT's inertia correction, and a backtracking
line search whose filter, with no constraint violation, is an Armijo
test with IPOPT's relaxations, second-order correction, watchdog and
tiny-step rule. This module reproduces that loop as a fixed-shape JAX
state machine, so ``"ipopt"`` can sit in a switching menu. It replaces
ADR 0003's casadi driver under the same name and hash on unbounded
tasks; a task with a box still runs IPOPT through casadi.

One transform backs both construction paths, as for the stepped scipy
entries (ADR 0011): :func:`ipopt_transform` is an optax transform whose
``params`` is always the point it evaluates next, and
:func:`ipopt_update` wraps it in a gradient ``UpdateClass``.

What it reproduces, and where it cannot (ADR 0014):

* **The second-order correction** is tried when the first, full-step
  trial of an iteration is rejected. Without constraints it solves the
  same system again without iterative refinement, so its point differs
  from the rejected one only by rounding. The port re-evaluates the
  rejected point there: one evaluation, as IPOPT almost always spends
  (it is free only when the two solves agree to the bit, which the port
  takes to happen exactly when the quasi-Newton matrix is still a
  multiple of the identity).
* **The exact Hessian is one evaluation.** IPOPT asks for it once per
  iteration, at the iterate. The transform then returns a zero step: the
  loop evaluates that point again, billed and recorded as one entry, and
  ``update`` takes the Hessian there.
* **A run lasts its whole budget.** Once IPOPT would stop, every step
  re-evaluates the point it would return. A non-finite proposal ends the
  run at the best point evaluated. A NaN loss is IPOPT's evaluation
  error: the line search cuts the step without a correction.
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
from jaxtyping import Array, Bool, Float, Int, PyTree

# Local
from l2co_optimizers._src.core.secant_pairs import warm_secant_pairs
from l2co_optimizers._src.core.state_transfer import (
    TransferBundle,
    _flat,
    warm_gradient_present,
    warm_inverse_curvature,
)
from l2co_optimizers._src.core.typing import LossFunction, StopFunction
from l2co_optimizers._src.core.update_class import UpdateClass
from l2co_optimizers._src.exact_hessian import HessianFn, checked_hessian
from l2co_optimizers._src.exact_hessian import (
    parts_hessian_fn as _parts_hessian_fn,
)
from l2co_optimizers._src.ipopt import _ipopt_whole_run_update
from l2co_optimizers._src.scipy_implementations import _loss_at
from l2co_optimizers._src.scipy_stepped import _stepped_update

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

#: The registry names this module provides, normalized.
IPOPT_PORT_OPTIMIZERS: frozenset[str] = frozenset({"ipopt"})

_HESSIANS = ("limited-memory", "exact")

#: IPOPT's constants, named as its options are.
_NLP_SCALING_MAX_GRADIENT = 100.0
_NLP_SCALING_MIN_VALUE = 1e-8
_ETA_PHI = 1e-8
_S_PHI = 2.3
_ALPHA_RED_FACTOR = 0.5
_WATCHDOG_SHORTENED_ITER_TRIGGER = 10
_WATCHDOG_TRIAL_ITER_MAX = 3
_LIMITED_MEMORY_MAX_SKIPPING = 2
_LIMITED_MEMORY_INIT_VAL_MIN = 1e-8
_LIMITED_MEMORY_INIT_VAL_MAX = 1e8
_OBJ_MAX_INC = 5.0
_FIRST_HESSIAN_PERTURBATION = 1e-4
_MIN_HESSIAN_PERTURBATION = 1e-20
_MAX_HESSIAN_PERTURBATION = 1e20
_PERTURB_INC_FACT_FIRST = 100.0
_PERTURB_INC_FACT = 8.0
_PERTURB_DEC_FACT = 1.0 / 3.0
_MU_LINEAR_DECREASE_FACTOR = 0.2
_MU_SUPERLINEAR_DECREASE_POWER = 1.5
_BARRIER_TOL_FACTOR = 10.0
_MU_MIN = 1e-300 / 11.0  # IPOPT's default: min(1e-11, 0.1 * tol / 10)
_TOL = 1e-300  # ipopt.py's convergence tolerance
#: The casadi driver's stall rule (``scipy_implementations``).
_STALL_ITERATIONS = 1000


#                                                                     State
# =============================================================================


class IpoptState(eqx.Module):
    """State of the stepped IPOPT port.

    Attributes
    ----------
    x : Float[Array, " n"]
        The point evaluated next.
    x_prev : Float[Array, " n"]
        The point evaluated before it; equal to ``x`` before the first
        step, on a Hessian step and while the run idles.
    started, done, want_hess, pending : Bool[Array, ""]
        The starting point has been evaluated; IPOPT has stopped and the
        run idles; the next step is a Hessian evaluation at ``x``; an
        iterate was accepted and a new iteration is due.
    df : Float[Array, ""]
        IPOPT's objective scaling factor, fixed at the starting point.
    xa, fa, ga : Array
        The iterate, and its scaled loss and gradient.
    dx, gbd : Array
        The search direction and the directional derivative ``ga . dx``.
    alpha : Float[Array, ""]
        The step size of the pending trial.
    nsteps : Int[Array, ""]
        Step cuts taken in this iteration's line search.
    tiny, soc : Bool[Array, ""]
        The pending trial is an unchecked tiny step; it is the
        second-order correction.
    ref_f, ref_gbd : Float[Array, ""]
        The loss and directional derivative the Armijo test compares
        against (the watchdog's stored ones while it runs).
    Sm, Ym, k, sigma : Array
        The limited-memory pairs (oldest first), how many are held, and
        the initial scaling ``sigma``.
    last_x, last_g, have_last, skipped : Array
        The previous iterate and gradient the next pair is formed from,
        and consecutive skipped updates.
    shortened, in_wd, wd_iter : Array
        Consecutive shortened steps; the watchdog is running; its trial
        iterations so far.
    wd_x, wd_f, wd_g, wd_dx, wd_gbd : Array
        The iterate the watchdog returns to, and its line-search data.
    mu, dlast : Float[Array, ""]
        The barrier parameter (only its changes matter here) and the
        last positive Hessian perturbation.
    best_x, best_f : Array
        The best point evaluated so far, by unscaled loss, and that loss.
    tiny_last, tiny_flag : Bool[Array, ""]
        The last iteration took a tiny step; two did in a row (IPOPT's
        tiny-step flag, read by the exact variant's mu update).
    xe, fe, ge : Array
        The point evaluated last, and its unscaled loss and gradient: a
        request for it is answered from these.
    stall : Int[Array, ""]
        Consecutive iterations answered without an evaluation.
    """

    x: Float[Array, " n"]
    x_prev: Float[Array, " n"]
    started: Bool[Array, ""]
    done: Bool[Array, ""]
    want_hess: Bool[Array, ""]
    pending: Bool[Array, ""]
    df: Float[Array, ""]
    xa: Float[Array, " n"]
    fa: Float[Array, ""]
    ga: Float[Array, " n"]
    dx: Float[Array, " n"]
    gbd: Float[Array, ""]
    alpha: Float[Array, ""]
    nsteps: Int[Array, ""]
    tiny: Bool[Array, ""]
    soc: Bool[Array, ""]
    ref_f: Float[Array, ""]
    ref_gbd: Float[Array, ""]
    Sm: Float[Array, "m n"]
    Ym: Float[Array, "m n"]
    k: Int[Array, ""]
    sigma: Float[Array, ""]
    last_x: Float[Array, " n"]
    last_g: Float[Array, " n"]
    have_last: Bool[Array, ""]
    skipped: Int[Array, ""]
    shortened: Int[Array, ""]
    in_wd: Bool[Array, ""]
    wd_iter: Int[Array, ""]
    wd_x: Float[Array, " n"]
    wd_f: Float[Array, ""]
    wd_g: Float[Array, " n"]
    wd_dx: Float[Array, " n"]
    wd_gbd: Float[Array, ""]
    mu: Float[Array, ""]
    dlast: Float[Array, ""]
    best_x: Float[Array, " n"]
    best_f: Float[Array, ""]
    tiny_last: Bool[Array, ""]
    tiny_flag: Bool[Array, ""]
    xe: Float[Array, " n"]
    fe: Float[Array, ""]
    ge: Float[Array, " n"]
    stall: Int[Array, ""]


def _init_state(x0: Array, m: int, mu_init: float) -> IpoptState:
    n = x0.shape[0]
    dtype = x0.dtype
    zero = jnp.zeros((), dtype)
    one = jnp.ones((), dtype)
    vec = jnp.zeros_like(x0)
    false = jnp.array(False)
    i0 = jnp.array(0, jnp.int32)
    return IpoptState(
        x=x0,
        x_prev=x0,
        started=false,
        done=false,
        want_hess=false,
        pending=false,
        df=one,
        xa=x0,
        fa=zero,
        ga=vec,
        dx=vec,
        gbd=zero,
        alpha=one,
        nsteps=i0,
        tiny=false,
        soc=false,
        ref_f=zero,
        ref_gbd=zero,
        Sm=jnp.zeros((m, n), dtype),
        Ym=jnp.zeros((m, n), dtype),
        k=i0,
        sigma=one,
        last_x=vec,
        last_g=vec,
        have_last=false,
        skipped=i0,
        shortened=i0,
        in_wd=false,
        wd_iter=i0,
        wd_x=vec,
        wd_f=zero,
        wd_g=vec,
        wd_dx=vec,
        wd_gbd=zero,
        mu=jnp.asarray(mu_init, dtype),
        dlast=zero,
        best_x=x0,
        best_f=jnp.asarray(jnp.inf, dtype),
        tiny_last=false,
        tiny_flag=false,
        xe=x0,
        fe=zero,
        ge=vec,
        stall=i0,
    )


def _replace(st: IpoptState, **fields: Any) -> IpoptState:
    names = tuple(fields)
    return eqx.tree_at(
        lambda s: tuple(getattr(s, f) for f in names),
        st,
        tuple(fields[f] for f in names),
    )


def _select(pred: Array, a: PyTree, b: PyTree) -> PyTree:
    return jax.tree.map(lambda u, v: jnp.where(pred, u, v), a, b)


#                                                  Limited-memory Hessian
# =============================================================================


def _lbfgs_update(st: IpoptState) -> IpoptState:
    """``LimMemQuasiNewtonUpdater::UpdateHessian`` (BFGS, ``scalar1``)."""
    eps = jnp.finfo(st.xa.dtype).eps
    m = st.Sm.shape[0]
    x, g = st.xa, st.ga
    reset = ~st.have_last | (st.skipped >= _LIMITED_MEMORY_MAX_SKIPPING)
    s = x - st.last_x
    y = g - st.last_g
    sty = s @ y
    skip = (jnp.max(jnp.abs(s)) < 100 * eps) | (
        sty <= jnp.sqrt(eps) * jnp.linalg.norm(s) * jnp.linalg.norm(y)
    )
    full = st.k >= m
    Sm_shift = jnp.where(full, jnp.roll(st.Sm, -1, axis=0), st.Sm)
    Ym_shift = jnp.where(full, jnp.roll(st.Ym, -1, axis=0), st.Ym)
    pos = jnp.minimum(st.k, m - 1)
    sigma_new = jnp.clip(
        sty / (s @ s),
        _LIMITED_MEMORY_INIT_VAL_MIN,
        _LIMITED_MEMORY_INIT_VAL_MAX,
    )
    update = ~reset & ~skip
    zero = jnp.zeros_like(st.Sm)
    return _replace(
        st,
        Sm=jnp.where(
            reset, zero, jnp.where(update, Sm_shift.at[pos].set(s), st.Sm)
        ),
        Ym=jnp.where(
            reset, zero, jnp.where(update, Ym_shift.at[pos].set(y), st.Ym)
        ),
        k=jnp.where(
            reset, 0, jnp.where(update, jnp.minimum(st.k + 1, m), st.k)
        ),
        sigma=jnp.where(
            reset, 1.0, jnp.where(update, sigma_new, st.sigma)
        ).astype(st.sigma.dtype),
        skipped=jnp.where(reset | update, 0, st.skipped + 1),
        last_x=x,
        last_g=g,
        have_last=jnp.array(True),
    )


def warm_seed(st: PyTree, bundle: TransferBundle) -> PyTree:
    """Seed IPOPT's limited-memory Hessian under ``warm`` (ADR 0016).

    IPOPT forms each pair on the next iteration from the last accepted
    point and its gradient, and wipes its memory when it has none. On a
    jump with a usable ``g_best`` the state takes ``x`` and ``g_best`` as
    that last point, in IPOPT's scaled units: the objective scale
    ``df`` is computed from ``g_best`` as the first evaluation computes
    it from the gradient there. The memory then holds the step pairs of
    the bundle, oldest first (:func:`~l2co_optimizers._src.core.
    secant_pairs.warm_secant_pairs`, ADR 0017), with ``sigma = df * s'y /
    s's`` of the newest. Without a pair it is empty with ``sigma = df / h0``
    (:func:`~l2co_optimizers._src.core.state_transfer.warm_inverse_curvature`),
    so the first step has RMS length sigma when ``h0`` came from it.
    Without ``g_best`` the state is unchanged: the first evaluation
    measures the gradient. A state of the casadi variant (a box, or an
    exact Hessian on a ``pass_rng`` loss) is returned unchanged.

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
    if not isinstance(st, IpoptState):
        return st
    dtype = st.xa.dtype
    apply = jnp.asarray(bundle.moves_iterate) & warm_gradient_present(bundle)
    g = jnp.where(apply, _flat(bundle.g_best), 0.0).astype(dtype)
    x = jnp.where(apply, _flat(bundle.x), st.last_x).astype(dtype)
    gmax = jnp.max(jnp.abs(g))
    df = jnp.maximum(
        jnp.where(
            gmax > _NLP_SCALING_MAX_GRADIENT,
            _NLP_SCALING_MAX_GRADIENT / jnp.where(gmax > 0, gmax, 1.0),
            1.0,
        ),
        _NLP_SCALING_MIN_VALUE,
    ).astype(dtype)

    pairs = warm_secant_pairs(bundle, st.Sm.shape[0])
    pair_ok = pairs.count > 0
    Sm = pairs.s.astype(dtype)
    Ym = df * pairs.y.astype(dtype)
    newest = jnp.maximum(pairs.count - 1, 0)
    s, y = Sm[newest], Ym[newest]
    h0, h_ok = warm_inverse_curvature(bundle)
    pair_sigma = jnp.dot(s, y) / jnp.where(pair_ok, jnp.dot(s, s), 1.0)
    sigma = jnp.where(pair_ok, pair_sigma, jnp.where(h_ok, df / h0, 1.0))
    sigma = jnp.clip(
        sigma, _LIMITED_MEMORY_INIT_VAL_MIN, _LIMITED_MEMORY_INIT_VAL_MAX
    ).astype(st.sigma.dtype)
    seeded = _replace(
        st,
        Sm=Sm,
        Ym=Ym,
        k=pairs.count.astype(st.k.dtype),
        sigma=sigma,
        last_x=x,
        last_g=df * g,
        have_last=jnp.array(True),
        skipped=jnp.zeros_like(st.skipped),
    )
    return _select(apply, seeded, st)


def _lbfgs_direction(st: IpoptState) -> Array:
    """``-B^{-1} g`` with ``B`` the limited-memory BFGS matrix.

    ``B`` is IPOPT's: initial matrix ``sigma I`` and the held pairs. Its
    inverse is applied by the two-loop recursion (initial inverse
    ``I / sigma``), the same matrix in ``O(m n)`` work rather than the
    dense ``O(n^3)`` solve; IPOPT's own MUMPS solve rounds differently
    from either.
    """
    m = st.Sm.shape[0]
    mask = jnp.arange(m) < st.k
    sy = jnp.sum(st.Sm * st.Ym, axis=1)
    rho = jnp.where(mask, 1.0 / jnp.where(mask, sy, 1.0), 0.0)

    def backward(q, i):
        a = rho[i] * (st.Sm[i] @ q)
        return q - a * st.Ym[i], a

    q, alphas = lax.scan(backward, st.ga, jnp.arange(m - 1, -1, -1))
    alphas = alphas[::-1]

    def forward(r, i):
        b = rho[i] * (st.Ym[i] @ r)
        return r + st.Sm[i] * (alphas[i] - b), None

    r, _ = lax.scan(forward, q / st.sigma, jnp.arange(m))
    return -r


#                                                          Exact Hessian
# =============================================================================


def _positive_definite(A: Array) -> Array:
    return jnp.all(jnp.isfinite(jnp.linalg.cholesky(A)))


def _perturbed_newton(st: IpoptState, H: Array) -> tuple[Array, Array]:
    """``PDPerturbationHandler``'s inertia correction, then the step.

    No perturbation first; then ``1e-4``, or a third of the last one,
    multiplied by 100 the first time (or after a jump past 1e5 times the
    last) and by 8 after that, until ``H + delta I`` factors.
    """
    n = H.shape[0]
    eye = jnp.eye(n, dtype=H.dtype)
    no_perturbation = _positive_definite(H)
    first = jnp.where(
        st.dlast == 0.0,
        _FIRST_HESSIAN_PERTURBATION,
        jnp.maximum(_MIN_HESSIAN_PERTURBATION, st.dlast * _PERTURB_DEC_FACT),
    ).astype(H.dtype)

    def cond(c):
        d, ok = c
        return ~ok & (d <= _MAX_HESSIAN_PERTURBATION)

    def body(c):
        d, _ = c
        d = jnp.where(
            (st.dlast == 0.0) | (1e5 * st.dlast < d),
            _PERTURB_INC_FACT_FIRST * d,
            _PERTURB_INC_FACT * d,
        )
        return d, _positive_definite(H + d * eye)

    d, _ = lax.while_loop(
        cond, body, (first, _positive_definite(H + first * eye))
    )
    delta = jnp.where(no_perturbation, 0.0, d).astype(H.dtype)
    dx = -jnp.linalg.solve(H + delta * eye, st.ga)
    return dx, jnp.where(delta > 0, delta, st.dlast)


def _calc_new_mu(mu: Array) -> Array:
    """``MonotoneMuUpdate::CalcNewMuAndTau``: the next, smaller mu."""
    return jnp.maximum(
        jnp.minimum(
            _MU_LINEAR_DECREASE_FACTOR * mu,
            mu**_MU_SUPERLINEAR_DECREASE_POWER,
        ),
        _MU_MIN,
    ).astype(mu.dtype)


def _mu_update(st: IpoptState) -> tuple[Array, Array]:
    """``MonotoneMuUpdate::UpdateBarrierParameter`` (exact variant).

    Without bounds the barrier is empty and its error is the gradient's
    max-norm. mu falls while that error is within ``10 mu`` (fast
    decrease), and at least once after a second tiny step in a row (the
    tiny-step flag); if the flag is up and mu cannot fall any more,
    IPOPT stops: "search direction becomes too small". Returns the new
    mu and whether to stop.
    """
    error = jnp.max(jnp.abs(st.ga))
    enter = (error <= _BARRIER_TOL_FACTOR * st.mu) | st.tiny_flag
    first = _calc_new_mu(st.mu)
    stop = enter & st.tiny_flag & (first == st.mu)

    def cond(c):
        mu, changed = c
        return changed & (error <= _BARRIER_TOL_FACTOR * mu)

    def body(c):
        mu, _ = c
        new = _calc_new_mu(mu)
        return new, new != mu

    mu, _ = lax.while_loop(
        cond, body, (first, enter & ~stop & (first != st.mu))
    )
    return jnp.where(enter & ~stop, mu, st.mu), stop


#                                                          The iteration
# =============================================================================


def _begin_iteration(
    st: IpoptState, exact: bool, H: Array | None
) -> IpoptState:
    """Start an iteration at the iterate: direction and line-search data.

    ``H`` is the exact Hessian at the iterate (scaled), or ``None``.
    """
    eps = jnp.finfo(st.xa.dtype).eps
    if exact:
        mu, stop = _mu_update(st)
        changed = mu != st.mu
        # The line search drops the watchdog when mu has changed.
        st = _replace(
            st,
            mu=mu,
            tiny_flag=jnp.array(False),
            done=st.done | stop,
            in_wd=st.in_wd & ~changed,
            shortened=jnp.where(changed, 0, st.shortened),
        )
        dx, dlast = _perturbed_newton(st, H)
        st = _replace(st, dlast=dlast)
    else:
        st = _lbfgs_update(st)
        dx = _lbfgs_direction(st)
    gbd = st.ga @ dx
    tiny = jnp.max(jnp.abs(dx) / (1.0 + jnp.abs(st.xa))) <= 10 * eps

    # A tiny step while the watchdog runs stops it: back to its stored
    # iterate and direction, searched from a full step.
    stop_wd = st.in_wd & tiny
    st = _select(
        stop_wd,
        _replace(
            st,
            in_wd=jnp.array(False),
            xa=st.wd_x,
            fa=st.wd_f,
            ga=st.wd_g,
            shortened=jnp.zeros_like(st.shortened),
        ),
        st,
    )
    dx = jnp.where(stop_wd, st.wd_dx, dx)
    gbd = jnp.where(stop_wd, st.wd_gbd, gbd)
    tiny = tiny & ~stop_wd

    start_wd = (
        (st.shortened >= _WATCHDOG_SHORTENED_ITER_TRIGGER) & ~st.in_wd & ~tiny
    )
    in_wd = st.in_wd | start_wd

    def keep(new, old):
        return jnp.where(start_wd, new, old)

    st = _replace(
        st,
        in_wd=in_wd,
        wd_iter=keep(0, st.wd_iter),
        wd_x=keep(st.xa, st.wd_x),
        wd_f=keep(st.fa, st.wd_f),
        wd_g=keep(st.ga, st.wd_g),
        wd_dx=keep(dx, st.wd_dx),
        wd_gbd=keep(gbd, st.wd_gbd),
        # A non-tiny iteration clears the memory of the last tiny step.
        tiny_last=st.tiny_last & tiny,
    )
    return _replace(
        st,
        dx=dx,
        gbd=gbd,
        alpha=jnp.ones_like(st.alpha),
        nsteps=jnp.zeros_like(st.nsteps),
        tiny=tiny,
        soc=jnp.array(False),
        pending=jnp.array(False),
        ref_f=jnp.where(in_wd, st.wd_f, st.fa),
        ref_gbd=jnp.where(in_wd, st.wd_gbd, gbd),
    )


def _acceptable(ft: Array, ref_f: Array, ref_gbd: Array, alpha: Array):
    """The filter line search's test with no constraint violation.

    An f-type trial (a descent direction) must satisfy Armijo with IPOPT's
    relative slack; any other is accepted unless the loss grows by more
    than ``obj_max_inc`` orders of magnitude. A non-finite loss is an
    evaluation error, never acceptable.
    """
    eps = jnp.finfo(ref_f.dtype).eps
    ftype = (ref_gbd < 0) & (alpha * jnp.abs(ref_gbd) ** _S_PHI > 0.0)
    armijo = (ft - ref_f) - _ETA_PHI * alpha * ref_gbd <= 10 * eps * jnp.abs(
        ref_f
    )
    base = jnp.where(jnp.abs(ref_f) > 10, jnp.log10(jnp.abs(ref_f)), 1.0)
    too_fast = (ft > ref_f) & (
        jnp.log10(jnp.maximum(ft - ref_f, 1e-300)) > _OBJ_MAX_INC + base
    )
    return jnp.where(ftype, armijo, ~too_fast) & jnp.isfinite(ft)


def _accept(st: IpoptState, x, f, g, shortened: Array) -> IpoptState:
    return _replace(
        st,
        xa=x,
        fa=f,
        ga=g,
        shortened=jnp.where(shortened, st.shortened + 1, 0),
        pending=jnp.array(True),
    )


def _judge_trial(st: IpoptState, x, f, g, exact: bool) -> IpoptState:
    """Accept or reject the trial at ``x`` (scaled ``f``, ``g``).

    The line search reads only the loss: a NaN gradient at a point it
    accepts surfaces at the next iteration's start.
    """
    eval_error = ~jnp.isfinite(f)

    def watchdog_trial(st):
        ok = _acceptable(f, st.ref_f, st.ref_gbd, jnp.ones_like(f))
        wd_iter = st.wd_iter + 1

        def go_on(st):
            st = _replace(
                st,
                in_wd=~ok,
                wd_iter=jnp.where(ok, st.wd_iter, wd_iter),
            )
            return _accept(st, x, f, g, jnp.array(False))

        def back(st):
            # Return to the stored iterate and backtrack from half its
            # direction.
            return _replace(
                st,
                in_wd=jnp.array(False),
                xa=st.wd_x,
                fa=st.wd_f,
                ga=st.wd_g,
                dx=st.wd_dx,
                gbd=st.wd_gbd,
                ref_f=st.wd_f,
                ref_gbd=st.wd_gbd,
                shortened=jnp.zeros_like(st.shortened),
                alpha=jnp.asarray(_ALPHA_RED_FACTOR, st.alpha.dtype),
                nsteps=jnp.zeros_like(st.nsteps),
                tiny=jnp.array(False),
            )

        # An evaluation error stops the watchdog at once.
        return lax.cond(
            (ok | (wd_iter <= _WATCHDOG_TRIAL_ITER_MAX)) & ~eval_error,
            go_on,
            back,
            st,
        )

    def cut(st):
        return _replace(
            st,
            alpha=st.alpha * _ALPHA_RED_FACTOR,
            nsteps=st.nsteps + 1,
            soc=jnp.array(False),
        )

    def tiny_step(st):
        # Taken unchecked. Two in a row raise the flag that lowers mu
        # (and so may stop an exact run).
        st = _replace(st, tiny_flag=st.tiny_last, tiny_last=jnp.array(True))
        return _accept(st, x, f, g, jnp.array(False))

    def line_search(st):
        ok = _acceptable(
            f, st.ref_f, st.ref_gbd, jnp.where(st.soc, 1.0, st.alpha)
        )

        def rejected(st):
            # The second-order correction follows a rejected full step,
            # not an evaluation error. With limited memory it is free
            # while the matrix is still sigma * I (the two solves then
            # agree to the bit); the exact Hessian's never is.
            soc = (st.nsteps == 0) & ~st.soc & ~eval_error
            if not exact:
                soc = soc & (st.k > 0)
            return lax.cond(
                soc, lambda s: _replace(s, soc=jnp.array(True)), cut, st
            )

        return lax.cond(
            ok,
            lambda s: _accept(s, x, f, g, s.nsteps > 0),
            rejected,
            st,
        )

    def not_tiny(st):
        return lax.cond(
            st.in_wd & (st.alpha == 1.0) & (st.nsteps == 0) & ~st.soc,
            watchdog_trial,
            line_search,
            st,
        )

    # A tiny step whose evaluation fails falls back to the line search.
    return lax.cond(st.tiny & ~eval_error, tiny_step, not_tiny, st)


def _start_next(st: IpoptState, exact: bool) -> IpoptState:
    """After an accepted point: stop, or start the next iteration.

    IPOPT checks convergence (a zero gradient) and the gradient's
    validity first; with the exact Hessian the next step then takes the
    Hessian, which starts the iteration.
    """
    pending = st.pending
    stop = pending & (
        (jnp.max(jnp.abs(st.ga)) <= _TOL) | ~jnp.all(jnp.isfinite(st.ga))
    )
    st = _replace(st, done=st.done | stop)
    go = pending & ~stop
    if exact:
        return _replace(st, want_hess=go, pending=jnp.array(False))
    return lax.cond(
        go,
        lambda s: _begin_iteration(s, exact, None),
        lambda s: _replace(s, pending=jnp.array(False)),
        st,
    )


def _request(st: IpoptState) -> Array:
    """The point IPOPT asks for next."""
    trial = st.xa + st.alpha * st.dx
    return jnp.where(st.want_hess | st.done, st.xa, trial)


def _tell(
    st: IpoptState, f_raw: Array, g_raw: Array, hessian_fn, exact: bool
) -> IpoptState:
    """Take the loss and gradient at ``st.x``; set the next ``x``."""
    x = st.x
    better = jnp.isfinite(f_raw) & (f_raw < st.best_f)
    st = _replace(
        st,
        best_x=jnp.where(better, x, st.best_x),
        best_f=jnp.where(better, f_raw, st.best_f),
        x_prev=x,
    )

    def first(st):
        gmax = jnp.max(jnp.abs(g_raw))
        df = jnp.maximum(
            jnp.where(
                gmax > _NLP_SCALING_MAX_GRADIENT,
                _NLP_SCALING_MAX_GRADIENT / gmax,
                1.0,
            ),
            _NLP_SCALING_MIN_VALUE,
        ).astype(st.df.dtype)
        # An invalid loss or gradient at the start ends the run there.
        invalid = ~(jnp.isfinite(f_raw) & jnp.all(jnp.isfinite(g_raw)))
        return _replace(
            st,
            started=jnp.array(True),
            df=df,
            xa=x,
            fa=df * f_raw,
            ga=df * g_raw,
            pending=~invalid,
            done=invalid,
        )

    def trial(st):
        st = _judge_trial(st, x, st.df * f_raw, st.df * g_raw, exact)
        return _start_next(st, exact)

    def hessian_step(st):
        # The point is re-evaluated only to bill the Hessian taken there.
        H = st.df * hessian_fn(x).astype(st.xa.dtype)
        st = _replace(st, want_hess=jnp.array(False))
        return lax.cond(
            jnp.all(jnp.isfinite(H)),
            lambda s: _begin_iteration(s, exact, H),
            lambda s: _replace(s, done=jnp.array(True)),
            st,
        )

    def told(st):
        if exact:
            st = lax.cond(
                st.want_hess,
                hessian_step,
                lambda s: lax.cond(
                    s.started,
                    trial,
                    lambda s_: _start_next(first(s_), exact),
                    s,
                ),
                st,
            )
        else:
            st = lax.cond(
                st.started,
                trial,
                lambda s: _start_next(first(s), exact),
                st,
            )
        return _replace(
            st, xe=x, fe=f_raw, ge=g_raw, stall=jnp.zeros_like(st.stall)
        )

    def cached(st):
        """IPOPT asks again for the point just evaluated: the driver
        answers from the values in hand, without an evaluation. The
        correction's re-evaluation and a Hessian are never answered so."""

        def cond(st):
            return (
                ~st.done
                & ~st.soc
                & ~st.want_hess
                & jnp.all(_request(st) == st.xe)
            )

        def body(st):
            st = _judge_trial(st, st.xe, st.df * st.fe, st.df * st.ge, exact)
            st = _start_next(st, exact)
            stall = st.stall + 1
            # The casadi driver stops IPOPT after this many iterations
            # without a new evaluation.
            return _replace(
                st, stall=stall, done=st.done | (stall >= _STALL_ITERATIONS)
            )

        return lax.while_loop(cond, body, st)

    def live(st):
        st = cached(told(st))
        nxt = _request(st)
        failed = ~jnp.all(jnp.isfinite(nxt))
        return _replace(
            st,
            x=jnp.where(failed, st.best_x, nxt),
            done=st.done | failed,
        )

    return lax.cond(st.done, lambda s: s, live, st)


#                                                               Transform
# =============================================================================


def ipopt_transform(
    hessian: str = "limited-memory",
    limited_memory_max_history: int | None = None,
    mu_init: float = 0.1,
    hessian_fn: HessianFn | None = None,
) -> optax.GradientTransformationExtraArgs:
    """IPOPT without bounds or constraints as a stepped optax transform.

    Parameters
    ----------
    hessian : str, optional
        ``"limited-memory"`` (default) or ``"exact"``.
    limited_memory_max_history : int or None, optional
        Correction pairs kept; ``None`` means IPOPT's default ``6``.
        Limited-memory only.
    mu_init : float, optional
        Initial barrier parameter. Without bounds it only decides when
        the exact variant's watchdog is reset.
    hessian_fn : callable or None, optional
        ``hessian_fn(x)``, the exact Hessian at a flat point. Needed with
        ``"exact"`` unless every ``update`` passes ``hessian_fn=``.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        ``init(params)`` and ``update(grads, state, params, *, value,
        hessian_fn=None)``, where ``grads`` and ``value`` are the gradient
        and loss at ``state.x``.

    Raises
    ------
    ValueError
        If ``hessian`` is unknown, ``limited_memory_max_history`` is
        given with ``"exact"`` or is below one.
    """
    if hessian not in _HESSIANS:
        raise ValueError(
            f"Unknown ipopt hessian {hessian!r}; expected 'limited-memory' "
            "or 'exact'."
        )
    exact = hessian == "exact"
    if exact and limited_memory_max_history is not None:
        raise ValueError(
            "limited_memory_max_history configures IPOPT's limited-memory "
            "Hessian; hessian='exact' does not use it."
        )
    m = 6 if limited_memory_max_history is None else limited_memory_max_history
    if m < 1:
        raise ValueError(
            f"ipopt needs limited_memory_max_history >= 1, got {m}."
        )
    default_hessian_fn = hessian_fn

    def init_fn(params: PyTree) -> IpoptState:
        flat, _ = ravel_pytree(params)
        return _init_state(flat, 1 if exact else m, mu_init)

    def update_fn(
        updates: PyTree,
        state: IpoptState,
        params: PyTree | None = None,
        *,
        value: Float[Array, ""] | None = None,
        hessian_fn: HessianFn | None = None,
        **extra_args: Any,
    ) -> tuple[PyTree, IpoptState]:
        del extra_args
        if value is None or params is None:
            raise ValueError(
                "ipopt unpacked into parts needs the loss at params: call "
                "update(grads, state, params, value=loss) (ADR 0011). A "
                "consumer that does not forward value= cannot host it."
            )
        hess = hessian_fn if hessian_fn is not None else default_hessian_fn
        if exact and hess is None:
            raise ValueError(
                "ipopt with hessian='exact' needs a hessian_fn, at "
                "construction or on update."
            )
        grad, _ = ravel_pytree(updates)
        dtype = state.x.dtype
        state = _tell(
            state,
            jnp.asarray(value, dtype),
            grad.astype(dtype),
            hess,
            exact,
        )
        flat_params, unravel = ravel_pytree(params)
        step = unravel(state.x.astype(flat_params.dtype) - flat_params)
        return step, state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def parts_hessian_fn(
    model: PyTree, loss_fn: LossFunction, pass_rng: bool
) -> HessianFn:
    """The exact Hessian for the parts path (see ``exact_hessian``)."""
    return _parts_hessian_fn(
        model, loss_fn, pass_rng, name="ipopt", adr="ADR 0014"
    )


#                                                                 Factory
# =============================================================================


def ipopt_update(
    *,
    model: PyTree,
    loss_fn: LossFunction,
    pass_rng: bool,
    opt_hash: int,
    bounded: tuple[float | None, float | None] | None = (None, None),
    stop_fn: StopFunction | None = None,
    hessian: str = "limited-memory",
    limited_memory_max_history: int | None = None,
    mu_init: float = 0.1,
) -> UpdateClass:
    """Construct the ``UpdateClass`` behind ``optimizer="ipopt"``.

    IPOPT, an interior-point method with a filter line search. By
    default it uses its limited-memory quasi-Newton Hessian; with
    ``hessian="exact"`` it is a Newton method on ``jax.hessian`` of the
    loss (ADR 0007). Without a box the JAX port runs
    (:func:`ipopt_transform`, ADR 0014): one evaluation per step, so it
    can sit in a switching menu and honours a ``stop_fn``. With a box,
    or with ``hessian="exact"`` on a stochastic loss, IPOPT runs whole
    through casadi (ADR 0003).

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
        Box. Without one the JAX port runs; with one, IPOPT through
        casadi, which never evaluates outside it.
    stop_fn : StopFunction or None, optional
        Stopping function; ``None`` never stops. Refused with a box.
    hessian : str, optional
        ``"limited-memory"`` (default) or ``"exact"``, each exact Hessian
        a recorded, billed evaluation.
    limited_memory_max_history : int or None, optional
        Correction pairs kept by the quasi-Newton Hessian; ``None`` means
        IPOPT's default ``6``. Limited-memory only.
    mu_init : float, optional
        Initial barrier parameter; IPOPT's default ``0.1``.

    Returns
    -------
    UpdateClass
        Without a box, a gradient ``UpdateClass`` with population size
        one; with one, a ``ScipyUpdateClass``.

    Raises
    ------
    ValueError
        If ``hessian`` is unknown, ``limited_memory_max_history`` is given
        with ``"exact"``, or ``stop_fn`` is given with a box.
    """
    bounded = (None, None) if bounded is None else tuple(bounded)
    if any(b is not None for b in bounded) or (
        hessian == "exact" and pass_rng
    ):
        return _ipopt_whole_run_update(
            model=model,
            loss_fn=loss_fn,
            pass_rng=pass_rng,
            opt_hash=opt_hash,
            bounded=bounded,
            stop_fn=stop_fn,
            hessian=hessian,
            limited_memory_max_history=limited_memory_max_history,
            mu_init=mu_init,
        )
    transform = ipopt_transform(
        hessian=hessian,
        limited_memory_max_history=limited_memory_max_history,
        mu_init=mu_init,
    )
    hessian_at = None
    if hessian == "exact":
        hessian_at = checked_hessian(
            _loss_at(model, loss_fn, pass_rng, bounded)
        )
    return _stepped_update(
        "ipopt",
        transform,
        model=model,
        loss_fn=loss_fn,
        pass_rng=pass_rng,
        opt_hash=opt_hash,
        bounded=bounded,
        stop_fn=stop_fn,
        hessian_at=hessian_at,
    )


ipopt_port_mapping = {"ipopt": Partial(ipopt_update)}
