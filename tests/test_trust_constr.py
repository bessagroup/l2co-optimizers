"""
``"trustconstr"``: scipy's trust-constr, ported to JAX (ADR 0013).

The gate has three layers, because the port cannot be bitwise equal to
scipy: it sums floating-point products in another order, and
ill-conditioned problems amplify that.

1. **The rules.** :mod:`tests.trust_constr_numpy`, a numpy twin of the
   port, evaluates exactly the points scipy evaluates, and asks for the
   Hessian at exactly the same points.
2. **The port.** From the twin's state, one JAX step takes the same
   accept/reject decision and radius as the twin, and proposes a point
   within the spread that perturbing the twin's inputs by one rounding
   error produces.
3. **End to end.** The registry entry runs scipy's trajectory on
   well-conditioned problems, and makes comparable progress on the rest.

Then the run rules (Hessian steps, idling, failure, ``stop_fn``,
``vmap``), the box and noisy-loss fallbacks, and the switching parts.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

import copy

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
import scipy.optimize as so

# Local
from l2co_optimizers import (
    PLAIN_RUN_OPTIMIZERS,
    BatchState,
    OptimizationStep,
)
from l2co_optimizers._src.core.state_transfer import (
    CONF_ABSENT,
    CONF_ESTIMATED,
    FAMILY_GRADIENT,
)
from l2co_optimizers._src.mapping import (
    constraint_handling,
    optimizer_mapping,
    optimizers,
)
from l2co_optimizers._src.optimizer_parts import (
    GradientParts,
    optimizer_parts,
)
from l2co_optimizers._src.scipy_implementations import (
    _TRUSTCONSTR_GTOL,
    _TRUSTCONSTR_XTOL,
    _UNREACHABLE,
    SCIPY_OPTIMIZERS,
    ScipyUpdateClass,
    _trustconstr_whole_run_update,
)
from l2co_optimizers._src.trust_constr import (
    TrustConstrState,
    trustconstr_transform,
    trustconstr_update,
)

from .toy_problems import quadratic_problem
from .trust_constr_numpy import TrustConstrTwin, run_twin

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

N = 300
DIMS = (2, 10, 40)
HESSIANS = ("bfgs", "exact")


def _sphere(x, **_):
    return jnp.sum(x * x)


def _ellipsoid(x, **_):
    w = 10.0 ** (6.0 * jnp.arange(x.shape[0]) / max(x.shape[0] - 1, 1))
    return jnp.sum(w * x * x)


def _rosenbrock(x, **_):
    return jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


def _rastrigin(x, **_):
    return 10.0 * x.shape[0] + jnp.sum(x * x - 10.0 * jnp.cos(2 * jnp.pi * x))


FUNCS = {
    "sphere": _sphere,
    "ellipsoid": _ellipsoid,
    "rosenbrock": _rosenbrock,
    "rastrigin": _rastrigin,
}
CASES = [
    (name, d, hessian) for hessian in HESSIANS for name in FUNCS for d in DIMS
]

#: Cases whose registry run agrees with scipy's over the whole budget:
#: the problem is well conditioned enough that reordered sums never
#: change a decision (layer 3).
STABLE = {
    ("sphere", 2, "bfgs"),
    ("sphere", 10, "bfgs"),
    ("rosenbrock", 2, "bfgs"),
    ("rastrigin", 2, "bfgs"),
    ("rastrigin", 10, "bfgs"),
    ("rastrigin", 40, "bfgs"),
    ("sphere", 2, "exact"),
    ("sphere", 10, "exact"),
    ("sphere", 40, "exact"),
    ("rosenbrock", 2, "exact"),
    ("rosenbrock", 10, "exact"),
    ("rastrigin", 2, "exact"),
    ("rastrigin", 10, "exact"),
    ("rastrigin", 40, "exact"),
}


def _x0(d, seed=0):
    return np.random.default_rng(seed + d).uniform(-3.0, 3.0, d)


def _np_fns(fn):
    """Host value-and-gradient and Hessian, float64."""
    vg = jax.jit(jax.value_and_grad(fn))
    hess = jax.jit(jax.hessian(fn))

    def value_and_grad(x):
        v, g = vg(jnp.asarray(x))
        return float(v), np.array(g, dtype=np.float64)

    def hessian(x):
        return np.array(hess(jnp.asarray(x)), dtype=np.float64)

    return value_and_grad, hessian


class _Budget(Exception):
    pass


def _scipy_points(value_and_grad, hessian, x0, exact, n):
    """The points scipy evaluates (at most ``n``) and its Hessian points,
    as the ``trustconstr`` entry configures it."""
    points, hessian_points = [], []

    def fg(x):
        if len(points) >= n:
            raise _Budget
        points.append(np.array(x, copy=True))
        return value_and_grad(x)

    def h(x):
        hessian_points.append(np.array(x, copy=True))
        return hessian(x)

    try:
        so.minimize(
            fg,
            x0,
            jac=True,
            hess=h if exact else so.BFGS(),
            method="trust-constr",
            options=dict(
                initial_tr_radius=1.0,
                gtol=_TRUSTCONSTR_GTOL,
                xtol=_TRUSTCONSTR_XTOL,
                maxiter=_UNREACHABLE,
            ),
        )
    except _Budget:
        pass
    return np.array(points), hessian_points


def _build(loss_fn, dim, factory=None, bounded=(None, None), **hp):
    factory = optimizer_mapping("trustconstr") if factory is None else factory
    stop_fn = hp.pop("stop_fn", None)
    return factory(
        **hp,
        **quadratic_problem(jnp.zeros(dim), loss_fn),
        opt_hash=7,
        bounded=bounded,
        stop_fn=stop_fn,
    )


def _run(update_class, n, params, key=None):
    key = jr.key(0) if key is None else key
    batch_state = BatchState.init(dataset={}, batch_size=None, key=key)
    opt_state = update_class.init_state(params, batch_state, {}, key)
    return eqx.filter_jit(update_class.run)(
        opt_state=opt_state,
        params=params,
        batch_state=batch_state,
        dataset={},
        key=key,
        n_iterations=n,
        verbose=False,
    )


def _losses(out):
    return np.asarray(out[5].output_min)


def _run_points(loss_fn, dim, n, params, **hp):
    """A registry entry's losses and evaluated points, step by step.

    Read from each step's history rather than from the loss, which
    ``jax.hessian`` also calls on a Hessian step.
    """
    update_class = _build(loss_fn, dim, **hp)
    step = jax.jit(update_class.step_fn)
    carry = (params, update_class.init_fn(params), jr.key(0))
    losses, points, fevals = [], [], []
    for _ in range(n):
        carry, history = step(carry, {})
        losses.append(np.asarray(history.loss)[0])
        points.append(np.asarray(jax.tree.leaves(history.params)[0])[0])
        fevals.append(int(history.fevals))
    return np.array(losses), np.stack(points), np.array(fevals)


# =============================================================================
#                                                    1. the rules, bitwise


@pytest.mark.parametrize(("name", "d", "hessian"), CASES)
def test_twin_evaluates_the_points_scipy_evaluates(name, d, hessian):
    with jax.enable_x64(True):
        exact = hessian == "exact"
        value_and_grad, hess = _np_fns(FUNCS[name])
        x0 = _x0(d)
        reference, reference_hessians = _scipy_points(
            value_and_grad, hess, x0, exact, N
        )
        n = len(reference)
        points, twin = run_twin(
            value_and_grad, x0, n, hessian_fn=hess if exact else None
        )
    np.testing.assert_array_equal(points, reference)
    if exact:
        k = len(reference_hessians)
        assert len(twin.hessian_points) >= k
        for ours, theirs in zip(
            twin.hessian_points[:k], reference_hessians, strict=True
        ):
            np.testing.assert_array_equal(ours, theirs)


# =============================================================================
#                                              2. the port, step by step


def _as_state(twin: TrustConstrTwin) -> TrustConstrState:
    def a(v):
        return jnp.asarray(np.array(v, dtype=np.float64))

    return TrustConstrState(
        x=a(twin.x),
        x_prev=a(twin.x),
        xa=a(twin.xa),
        fa=a(twin.fa),
        ga=a(twin.ga),
        B=a(twin.B_full),
        first=jnp.array(twin.first),
        xe=a(twin.xe),
        fe=a(twin.fe),
        ge=a(twin.ge),
        radius=a(twin.radius),
        penalty=a(twin.penalty),
        prev_penalty=a(twin.prev_penalty),
        d=a(twin.d),
        pred=a(twin.pred),
        best_x=a(twin.best_x),
        best_f=a(twin.best_f),
        started=jnp.array(twin.started),
        want_hess=jnp.array(False),
        done=jnp.array(twin.done),
    )


_EPS = np.finfo(np.float64).eps


def _nudged_step(twin, f, g, rng):
    """The twin's next point after a one-ulp nudge of its inputs.

    The gradient told, the accepted gradient and ``B`` each move by one
    relative rounding error in random directions: how far that moves
    the next point is how far any reordering of the arithmetic may.
    """
    nudged = copy.deepcopy(twin)
    g = g * (1 + _EPS * rng.choice([-1, 1], g.shape))
    if nudged.started:
        nudged.ga = nudged.ga * (1 + _EPS * rng.choice([-1, 1], g.shape))
        signs = rng.choice([-1, 1], nudged.B.shape)
        nudged.B = nudged.B * (1 + _EPS * (signs + signs.T) / 2)
    nudged.tell(f, g)
    return nudged.x


class _CountingTwin(TrustConstrTwin):
    """The twin, counting iterations answered from scipy's cache."""

    cached = 0

    def _judge(self, x_new, f_new, g_new):
        if self.started and f_new is self.fe and x_new is not self.x:
            self.cached += 1
        return super()._judge(x_new, f_new, g_new)


@pytest.mark.parametrize(("name", "d", "hessian"), CASES)
def test_one_step_matches_the_twin_within_rounding(name, d, hessian):
    """From the same state, the port decides as the twin decides, and its
    next point is as close to the twin's as one rounding error in the
    twin's inputs brings it: the median, 99th percentile and largest
    deviation each within ten times the twin's own.

    Steps where scipy's cache answers a trial are skipped: the cache
    compares points bit for bit, and a point recomputed by another
    implementation from a copied state need not match the copied one.
    """
    with jax.enable_x64(True):
        exact = hessian == "exact"
        fn = FUNCS[name]
        value_and_grad, hess = _np_fns(fn)
        transform = trustconstr_transform(
            hessian=hessian,
            hessian_fn=jax.jit(jax.hessian(fn)) if exact else None,
        )
        update = jax.jit(
            lambda st, f, g: transform.update(g, st, st.x, value=f)[1]
        )
        twin = _CountingTwin(_x0(d), hess if exact else None)
        rng = np.random.default_rng(d)
        port_dev, nudge_dev, compared = [], [], 0
        for _ in range(N):
            if twin.done:
                break
            state = _as_state(twin)
            before = copy.deepcopy(twin)
            f, g = value_and_grad(twin.x)
            state = update(state, jnp.asarray(f), jnp.asarray(g))
            while bool(state.want_hess):
                state = update(state, jnp.asarray(f), jnp.asarray(g))
            cached_before = twin.cached
            twin.tell(f, g)
            if twin.cached != cached_before or twin.done:
                continue
            compared += 1
            # The decision on the trial just evaluated uses the copied
            # state only, so it must be the twin's exactly; the new
            # radius scales the step's norm, which numpy's nrm2 and
            # JAX's sqrt(dot) may round one ulp apart.
            np.testing.assert_array_equal(np.asarray(state.xa), twin.xa)
            np.testing.assert_allclose(
                float(state.radius), twin.radius, rtol=1e-14
            )
            step = np.linalg.norm(twin.x - twin.xa) + 1e-300
            port_dev.append(
                np.linalg.norm(np.asarray(state.x) - twin.x) / step
            )
            nudge_dev.append(
                max(
                    np.linalg.norm(_nudged_step(before, f, g, rng) - twin.x)
                    for _ in range(4)
                )
                / step
            )
    assert compared > 0
    port_dev, nudge_dev = np.array(port_dev), np.array(nudge_dev)
    for q in (0.5, 0.99, 1.0):
        envelope = 10 * np.quantile(nudge_dev, q) + 1e-12
        assert np.quantile(port_dev, q) <= envelope, (q, port_dev.max())


# =============================================================================
#                                                       3. end to end


@pytest.mark.parametrize(("name", "d", "hessian"), CASES)
def test_registry_run_follows_scipy(name, d, hessian):
    with jax.enable_x64(True):
        fn = FUNCS[name]
        params = jnp.asarray(_x0(d))[None]
        ours = _losses(_run(_build(fn, d, hessian=hessian), N, params))
        reference = _losses(
            _run(
                _build(
                    fn,
                    d,
                    factory=_trustconstr_whole_run_update,
                    hessian=hessian,
                ),
                N,
                params,
            )
        )
    assert np.isfinite(ours).all()
    if (name, d, hessian) in STABLE:
        np.testing.assert_allclose(ours, reference, rtol=1e-9, atol=1e-20)
    else:
        # Reordered sums change the trajectory; the progress must not.
        assert ours.min() <= 10 * reference.min() + 1e-6 * ours[0]


# =============================================================================
#                                                          4. run rules


def test_exact_hessian_steps_are_billed_evaluations_at_the_same_point():
    """With the exact Hessian, each one is a step that re-evaluates the
    point it is taken at: the run bills what scipy's driver bills."""
    with jax.enable_x64(True):
        d = 2
        params = jnp.asarray(_x0(d))[None]
        # 20 steps: well before the run stops and starts idling.
        _, points, fevals = _run_points(
            _rosenbrock, d, 20, params, hessian="exact"
        )
        value_and_grad, hess = _np_fns(_rosenbrock)
        _, twin = run_twin(value_and_grad, _x0(d), 20, hessian_fn=hess)
    assert not twin.done
    repeats = [
        i
        for i in range(1, len(points))
        if np.array_equal(points[i], points[i - 1])
    ]
    # Each repeat is a Hessian step at the point evaluated the step
    # before, and they are the points scipy takes its Hessians at.
    assert len(repeats) > 0
    np.testing.assert_allclose(
        points[repeats],
        np.stack(twin.hessian_points[: len(repeats)]),
        rtol=1e-9,
    )
    np.testing.assert_array_equal(fevals, 1)


def test_final_point_is_re_evaluated_until_the_budget():
    with jax.enable_x64(True):
        d = 2
        params = jnp.asarray(_x0(d))[None]
        losses, points, _ = _run_points(_rosenbrock, d, 200, params)
        value_and_grad, _ = _np_fns(_rosenbrock)
        _, twin = run_twin(value_and_grad, _x0(d), 200)
    assert twin.done
    moved = [
        i
        for i in range(len(points))
        if not np.array_equal(points[i], points[-1])
    ]
    stopped = moved[-1] + 1
    assert stopped < 100
    np.testing.assert_allclose(points[-1], twin.xa, rtol=1e-12)
    np.testing.assert_array_equal(losses[stopped:], losses[-1])


def _cliff(x, **_):
    """``2 |x|^2``, whose value and gradient turn NaN past |x_i| = 2."""
    return 2.0 * jnp.sum(x * x) + 0.0 * jnp.sqrt(2.0 - jnp.max(jnp.abs(x)))


def test_failure_idles_at_the_best_point():
    """A NaN loss reaches the method and never becomes the best. It
    poisons the BFGS matrix, the next proposal is non-finite, and the run
    re-evaluates the best point to the budget -- as scipy's driver does."""
    with jax.enable_x64(True):
        # BFGS starts from B = I, so the first trial is x0 - 4 x0 = -3 x0.
        params = jnp.array([[1.0, 1.0]])
        losses, points, _ = _run_points(
            _cliff, 2, 20, params, initial_tr_radius=50.0
        )
        reference = _losses(
            _run(
                _build(
                    _cliff,
                    2,
                    factory=_trustconstr_whole_run_update,
                    initial_tr_radius=50.0,
                ),
                20,
                params,
            )
        )
    assert np.isfinite(losses[0]) and np.isnan(losses[1])
    np.testing.assert_array_equal(losses[2:], losses[0])
    np.testing.assert_array_equal(
        points[2:], np.broadcast_to(points[0], points[2:].shape)
    )
    np.testing.assert_array_equal(losses, reference)


def _cliff_beyond(x, **_):
    """``2 |x - 3|^2``, NaN past |x_i| = 2: the minimiser is out of reach."""
    return 2.0 * jnp.sum((x - 3.0) ** 2) + 0.0 * jnp.sqrt(
        2.0 - jnp.max(jnp.abs(x))
    )


def test_a_nan_trial_idles_at_the_best_point_not_forever():
    """A finite trial whose loss is NaN leaves the ratio test undecided:
    the radius and the iterate stay, so the next proposal is the same,
    cached trial. The port used to judge it again and again inside one
    step, forever (l2co-optimizers#80). Now the run idles at the best
    point, as scipy's whole run does. Only the exact Hessian gets here:
    with BFGS the NaN poisons the matrix and the next proposal is not
    finite (``test_failure_idles_at_the_best_point``)."""
    hp = {"initial_tr_radius": 50.0, "hessian": "exact"}
    with jax.enable_x64(True):
        # From the origin the first trial is the minimiser, (3, 3).
        params = jnp.array([[0.0, 0.0]])
        losses, _, fevals = _run_points(_cliff_beyond, 2, 20, params, **hp)
        reference = _losses(
            _run(
                _build(
                    _cliff_beyond,
                    2,
                    factory=_trustconstr_whole_run_update,
                    **hp,
                ),
                20,
                params,
            )
        )
    np.testing.assert_array_equal(fevals, 1)
    # x0, its Hessian, the NaN trial at (3, 3), then x0 to the budget.
    assert np.isnan(losses[2])
    np.testing.assert_array_equal(np.delete(losses, 2), losses[0])
    np.testing.assert_array_equal(losses, reference)


def _kink_at_origin(x, **_):
    """``|x|^2`` plus ``0 * sum |x|^1.5``: finite loss and gradient at the
    origin, but a Hessian that is not finite there (``|x|^-0.5``)."""
    return jnp.sum(x**2) + 0.0 * jnp.sum(jnp.abs(x) ** 1.5)


def test_a_non_finite_hessian_idles_at_the_best_point_not_forever():
    """With a Hessian that is not finite at the iterate, the zero step's
    predicted reduction is NaN (``inf * 0``), so the cached trial's ratio
    is NaN although its loss is finite: neither accepted nor shrunk, it
    was judged again and again inside one step, forever. A CUTEst SNAIL
    run hit this at x ~ 1e-90, where the Hessian overflows. Now the run
    idles at the best point, as scipy's whole run does once it stalls."""
    hp = {"hessian": "exact"}
    with jax.enable_x64(True):
        params = jnp.array([[0.0, 0.0]])
        losses, _, fevals = _run_points(_kink_at_origin, 2, 10, params, **hp)
        reference = _losses(
            _run(
                _build(
                    _kink_at_origin,
                    2,
                    factory=_trustconstr_whole_run_update,
                    **hp,
                ),
                10,
                params,
            )
        )
    np.testing.assert_array_equal(fevals, 1)
    np.testing.assert_array_equal(losses, 0.0)
    np.testing.assert_array_equal(losses, reference)


def test_honours_a_stopping_criterion():
    def below(history, state):
        return jnp.nanmin(history.loss) < 1e-3

    with jax.enable_x64(True):
        out = _run(_build(_sphere, 3, stop_fn=below), 100, jnp.ones((1, 3)))
    losses = _losses(out)
    stopped = np.flatnonzero(np.isnan(losses))
    assert stopped.size > 0, "the criterion should have fired"
    assert np.all(np.isnan(losses[stopped[0] :]))


@pytest.mark.parametrize("hessian", HESSIANS)
def test_batch_run_matches_single_runs(hessian):
    with jax.enable_x64(True):
        update_class = _build(_rosenbrock, 2, hessian=hessian)
        n_realizations, n = 3, 60
        key = jr.key(0)
        batch_state = BatchState.init(dataset={}, batch_size=None, key=key)
        params = jr.normal(key, (n_realizations, 1, 2), dtype=jnp.float64)
        keys = jr.split(key, n_realizations)
        opt_state = eqx.filter_vmap(
            update_class.init_state, in_axes=(0, None, None, 0)
        )(params, batch_state, {}, keys)
        batched = eqx.filter_jit(update_class.batch_run)(
            opt_state=opt_state,
            params=params,
            batch_state=batch_state,
            dataset={},
            key=keys,
            n_iterations=n,
            verbose=False,
        )
        for r in range(n_realizations):
            single = _run(update_class, n, params[r], key=keys[r])
            np.testing.assert_allclose(
                np.asarray(batched[5].output_min[r]),
                _losses(single),
                rtol=1e-9,
                atol=1e-20,
            )


@pytest.mark.parametrize("hessian", HESSIANS)
def test_runs_in_float32(hessian):
    with jax.enable_x64(False):
        out = _run(
            _build(_rosenbrock, 4, hessian=hessian),
            80,
            jnp.full((1, 4), -1.0, dtype=jnp.float32),
        )
    losses = _losses(out)
    assert losses.dtype == np.float32
    assert np.isfinite(losses).all()
    assert losses.min() < 1e-2 * losses[0]


def test_initial_tr_radius_changes_the_run():
    with jax.enable_x64(True):
        params = jnp.asarray(_x0(3))[None]
        default = _losses(_run(_build(_rosenbrock, 3), 40, params))
        changed = _losses(
            _run(_build(_rosenbrock, 3, initial_tr_radius=0.05), 40, params)
        )
    assert not np.array_equal(default, changed)


@pytest.mark.parametrize(
    ("hp", "match"),
    [
        ({"hessian": "limited-memory"}, "Unknown trustconstr hessian"),
        ({"initial_tr_radius": 0.0}, "initial_tr_radius > 0"),
    ],
)
def test_refuses_bad_settings(hp, match):
    with pytest.raises(ValueError, match=match):
        _build(_sphere, 3, **hp)


# =============================================================================
#                                                   5. registry and fallbacks


def test_registered_and_switchable():
    assert optimizers["trustconstr"].func is trustconstr_update
    assert optimizer_mapping("trust-constr") is optimizers["trustconstr"]
    assert "trustconstr" not in SCIPY_OPTIMIZERS
    assert "trustconstr" not in PLAIN_RUN_OPTIMIZERS
    assert constraint_handling("trustconstr") == "general"


def test_without_a_box_it_runs_the_port():
    update_class = _build(_sphere, 3)
    assert not isinstance(update_class, ScipyUpdateClass)
    assert update_class.family == FAMILY_GRADIENT
    assert update_class.popsize == 1


@pytest.mark.parametrize("hessian", HESSIANS)
def test_a_box_keeps_scipys_interior_point_method(hessian):
    update_class = _build(_sphere, 3, bounded=(-1.0, 1.0), hessian=hessian)
    assert isinstance(update_class, ScipyUpdateClass)


def test_a_stochastic_loss_with_an_exact_hessian_keeps_the_driver():
    """The driver takes each Hessian on its point's own sample."""

    def noisy(x, *, key, **_):
        return jnp.sum(x * x) * (1.0 + 0.1 * jr.normal(key))

    update_class = optimizer_mapping("trustconstr")(
        **quadratic_problem(jnp.zeros(3), noisy, True),
        opt_hash=7,
        bounded=(None, None),
        stop_fn=None,
        hessian="exact",
    )
    assert isinstance(update_class, ScipyUpdateClass)


# =============================================================================
#                                                       6. switching parts


def _parts(loss_fn=_rosenbrock, dim=3, pass_rng=False, **hp):
    return optimizer_parts(
        OptimizationStep(optimizer="trustconstr", hyperparameters=hp),
        **quadratic_problem(jnp.zeros(dim), loss_fn, pass_rng),
    )


def _drive(parts, loss_fn, x0, n):
    """Step the parts as a switching loop does: evaluate at params, hand
    the loss and gradient to ``update``, apply the step."""
    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    update = jax.jit(
        lambda g, s, p, v: parts.transform.update(g, s, p, value=v)
    )
    params, state = x0, parts.transform.init(x0)
    points = []
    for _ in range(n):
        points.append(params)
        value, grad = value_and_grad(params)
        step, state = update(grad, state, params, value)
        params = params + step
    return np.stack(points), state


def test_unpacks_into_gradient_parts():
    parts = _parts()
    assert isinstance(parts, GradientParts)
    assert parts.popsize == 1
    assert parts.max_fevals_per_step is None
    assert parts.family == FAMILY_GRADIENT


@pytest.mark.parametrize("hessian", HESSIANS)
def test_parts_evaluate_the_points_the_registry_path_evaluates(hessian):
    with jax.enable_x64(True):
        x0 = jnp.array([-1.2, 1.0, -0.5])
        _, registry, _ = _run_points(
            _rosenbrock, 3, 40, x0[None], hessian=hessian
        )
        points, _ = _drive(_parts(hessian=hessian), _rosenbrock, x0, 40)
    np.testing.assert_allclose(points, registry, rtol=1e-8, atol=1e-8)


def test_parts_refuse_an_exact_hessian_on_a_stochastic_loss():
    def noisy(x, *, key, **_):
        return jnp.sum(x * x) * (1.0 + 0.1 * jr.normal(key))

    with pytest.raises(ValueError, match="stochastic"):
        _parts(noisy, pass_rng=True, hessian="exact")


def test_parts_refuse_an_update_without_the_loss():
    parts = _parts()
    x0 = jnp.zeros(3)
    state = parts.transform.init(x0)
    with pytest.raises(ValueError, match="value="):
        parts.transform.update(jax.grad(_rosenbrock)(x0), state, x0)


def test_parts_report_their_last_move_as_scale():
    parts = _parts()
    x0 = jnp.zeros(3)
    state = parts.transform.init(x0)
    _, conf = parts.transfer_read_fn(state)
    assert float(conf) == CONF_ABSENT
    _, state = _drive(parts, _rosenbrock, x0, 3)
    sigma, conf = parts.transfer_read_fn(state)
    step = state.x - state.x_prev
    assert float(conf) == CONF_ESTIMATED
    np.testing.assert_allclose(sigma, jnp.sqrt(jnp.mean(step**2)), rtol=1e-6)
    assert parts.transfer_write_fn.__name__ == "write_none"
