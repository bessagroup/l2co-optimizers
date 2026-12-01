"""
``"ipopt"``: IPOPT, ported to JAX (ADR 0014).

IPOPT is C++ with MUMPS, so no numpy twin can match it bitwise; the port
is held to IPOPT itself, run through casadi with the options
``ipopt.py`` passes and recorded point by point:

1. **Exact Hessian.** The port evaluates IPOPT's points, its Hessian
   requests included, on every case.
2. **Limited memory.** The port evaluates IPOPT's points throughout on
   well-conditioned cases, and up to where rounding takes over on the
   rest: IPOPT's second-order-correction point differs from the rejected
   one by rounding, which the port cannot reproduce.
3. **End to end,** the registry run makes IPOPT's progress.

Then the run rules (Hessian steps, idling, failure, ``stop_fn``,
``vmap``), the box and noisy-loss fallbacks, and the switching parts.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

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
from l2co_optimizers._src.ipopt import (
    _ipopt_minimize,
    _ipopt_whole_run_update,
)
from l2co_optimizers._src.ipopt_port import (
    ipopt_transform,
    ipopt_update,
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
from l2co_optimizers._src.scipy_implementations import ScipyUpdateClass

from .toy_problems import quadratic_problem

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

N = 300
DIMS = (2, 10, 40)
HESSIANS = ("limited-memory", "exact")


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
CASES = [(name, d) for name in FUNCS for d in DIMS]

#: Limited-memory cases the port follows over the whole budget; on the
#: others rounding in the second-order correction takes over after at
#: least ``_LM_SHARED_PREFIX`` evaluations.
LM_STABLE = {
    ("sphere", 2),
    ("sphere", 10),
    ("sphere", 40),
    ("ellipsoid", 2),
    ("rosenbrock", 2),
    ("rastrigin", 2),
    ("rastrigin", 10),
    ("rastrigin", 40),
}
_LM_SHARED_PREFIX = 30


def _x0(d, seed=0):
    return np.random.default_rng(seed + d).uniform(-3.0, 3.0, d)


class _Budget(Exception):
    pass


class _Recorder:
    """The driver ``_ipopt_minimize`` calls, recording every evaluation
    (value and gradient, or Hessian) in order, up to ``n``."""

    def __init__(self, fn, n):
        self._vg = jax.jit(jax.value_and_grad(fn))
        self._h = jax.jit(jax.hessian(fn))
        self.n = n
        self.points: list[np.ndarray] = []

    def _record(self, x):
        if len(self.points) >= self.n:
            raise _Budget
        self.points.append(np.array(x, copy=True))

    def value_and_grad(self, x):
        self._record(x)
        v, g = self._vg(jnp.asarray(x))
        return float(v), np.asarray(g, dtype=np.float64)

    def hessian(self, x):
        self._record(x)
        return np.asarray(self._h(jnp.asarray(x)), dtype=np.float64)

    def stalled(self):
        return False


def _ipopt_points(fn, x0, exact, n=N):
    """The points IPOPT evaluates, as ``ipopt.py`` configures it, and
    the point it returns (``None`` if the budget ran out first)."""
    recorder = _Recorder(fn, n)
    options = {"mu_init": 0.1}
    if not exact:
        options["limited_memory_max_history"] = 6
    try:
        x = _ipopt_minimize(
            recorder, x0, None, options=options, exact_hessian=exact
        )
    except _Budget:
        x = None
    return np.array(recorder.points), x


def _port_points(fn, x0, hessian, n=N):
    """The points the transform asks for over ``n`` steps."""
    exact = hessian == "exact"
    transform = ipopt_transform(
        hessian=hessian,
        hessian_fn=jax.jit(jax.hessian(fn)) if exact else None,
    )
    value_and_grad = jax.jit(jax.value_and_grad(fn))
    update = jax.jit(lambda st, v, g: transform.update(g, st, st.x, value=v))
    state = transform.init(jnp.asarray(x0))
    points = []
    for _ in range(n):
        points.append(np.asarray(state.x))
        v, g = value_and_grad(state.x)
        _, state = update(state, v, g)
    return np.array(points), state


def _build(loss_fn, dim, factory=None, bounded=(None, None), **hp):
    factory = optimizer_mapping("ipopt") if factory is None else factory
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
    """A registry entry's losses and evaluated points, step by step."""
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
#                                                     1. the exact Hessian


@pytest.mark.parametrize(("name", "d"), CASES)
def test_exact_hessian_evaluates_ipopts_points(name, d):
    """Every value-and-gradient and every Hessian IPOPT asks for, in
    order: the port's Hessian steps fall where IPOPT's requests do."""
    with jax.enable_x64(True):
        fn = FUNCS[name]
        reference, _ = _ipopt_points(fn, _x0(d), exact=True)
        ours, _ = _port_points(fn, _x0(d), "exact", n=len(reference))
    # rtol: on ill-conditioned cases platform rounding accumulates
    # (rosenbrock-40 drifts ~1e-7 relative on macOS, #83).
    np.testing.assert_allclose(ours, reference, rtol=1e-6, atol=1e-8)


# =============================================================================
#                                                     2. limited memory


@pytest.mark.parametrize(("name", "d"), CASES)
def test_limited_memory_evaluates_ipopts_points(name, d):
    with jax.enable_x64(True):
        fn = FUNCS[name]
        reference, _ = _ipopt_points(fn, _x0(d), exact=False)
        n = len(reference)
        ours, _ = _port_points(fn, _x0(d), "limited-memory", n=n)
    k = n if (name, d) in LM_STABLE else min(n, _LM_SHARED_PREFIX)
    np.testing.assert_allclose(ours[:k], reference[:k], rtol=0, atol=1e-10)


# =============================================================================
#                                                       3. end to end


@pytest.mark.parametrize("hessian", HESSIANS)
@pytest.mark.parametrize(("name", "d"), CASES)
def test_registry_run_makes_ipopts_progress(name, d, hessian):
    with jax.enable_x64(True):
        fn = FUNCS[name]
        params = jnp.asarray(_x0(d))[None]
        ours = _losses(_run(_build(fn, d, hessian=hessian), N, params))
        reference = _losses(
            _run(
                _build(
                    fn, d, factory=_ipopt_whole_run_update, hessian=hessian
                ),
                N,
                params,
            )
        )
    assert np.isfinite(ours).all()
    assert ours.min() <= 10 * reference.min() + 1e-6 * ours[0]


#: Cases IPOPT ends by itself within the budget: at a zero gradient, or
#: (exact Hessian) once its search direction stays too small.
STOPS = [(name, d, "exact") for name, d in CASES] + [
    ("sphere", 2, "limited-memory"),
    ("sphere", 10, "limited-memory"),
    ("sphere", 40, "limited-memory"),
    ("rosenbrock", 2, "limited-memory"),
]


@pytest.mark.parametrize(("name", "d", "hessian"), STOPS)
def test_stops_where_ipopt_stops(name, d, hessian):
    """After IPOPT returns, the port re-evaluates IPOPT's point to the
    budget, as the casadi driver does."""
    with jax.enable_x64(True):
        fn = FUNCS[name]
        reference, returned = _ipopt_points(
            fn, _x0(d), exact=hessian == "exact"
        )
        assert returned is not None, "IPOPT should stop within the budget"
        ours, state = _port_points(fn, _x0(d), hessian, n=len(reference) + 40)
    assert bool(state.done)
    np.testing.assert_allclose(ours[-1], returned, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(
        ours[-20:], np.broadcast_to(ours[-1], (20, d))
    )


def _nan_at_start(x, **_):
    return jnp.where(jnp.all(x == 1.0), jnp.nan, jnp.sum(x * x))


def _nan_beyond_two(x, **_):
    """``2 |x|^2``, NaN (value and gradient) once any |x_i| reaches 2."""
    return 2.0 * jnp.sum(x * x) + 0.0 * jnp.sqrt(2.0 - jnp.max(jnp.abs(x)))


def _nan_gradient_beyond_two(x, **_):
    """``2 |x|^2`` with a NaN gradient (a finite value) past |x_i| = 2."""
    bad = jax.lax.stop_gradient(jnp.max(jnp.abs(x)) >= 2.0)
    return 2.0 * jnp.sum(x * x) + jnp.where(
        bad, 0.0 * jnp.sqrt(-(x[0] ** 2) - 1.0), 0.0
    )


@pytest.mark.parametrize("hessian", HESSIANS)
@pytest.mark.parametrize(
    "loss_fn", [_nan_at_start, _nan_beyond_two, _nan_gradient_beyond_two]
)
def test_evaluation_errors_are_handled_as_ipopt_handles_them(loss_fn, hessian):
    """A NaN at the start, a NaN loss at a trial (the step is cut, no
    correction), a NaN gradient at an accepted point (the run stops
    there): the port records the losses the casadi path records."""
    with jax.enable_x64(True):
        # The first full step from B = I (or the Hessian 4 I) is
        # x0 - 4 x0 = -3 x0, past the cliff at |x_i| = 2.
        params = jnp.ones((1, 2))
        ours = _losses(_run(_build(loss_fn, 2, hessian=hessian), 30, params))
        reference = _losses(
            _run(
                _build(
                    loss_fn,
                    2,
                    factory=_ipopt_whole_run_update,
                    hessian=hessian,
                ),
                30,
                params,
            )
        )
    np.testing.assert_allclose(ours, reference, rtol=1e-12, atol=0)


# =============================================================================
#                                                          4. run rules


def test_exact_hessian_steps_are_billed_evaluations_at_the_same_point():
    with jax.enable_x64(True):
        params = jnp.asarray(_x0(2))[None]
        _, points, fevals = _run_points(
            _rosenbrock, 2, 20, params, hessian="exact"
        )
    repeats = [
        i
        for i in range(1, len(points))
        if np.array_equal(points[i], points[i - 1])
    ]
    # One Hessian per iteration: after the start, and after each accepted
    # step, the point is evaluated again.
    assert repeats[0] == 1
    assert len(repeats) >= 5
    np.testing.assert_array_equal(fevals, 1)


def test_honours_a_stopping_criterion():
    def below(history, state):
        return jnp.nanmin(history.loss) < 1e-3

    with jax.enable_x64(True):
        out = _run(
            _build(_rosenbrock, 3, stop_fn=below), 300, jnp.zeros((1, 3))
        )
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
            # Batched linear solves sum in another order, so lanes agree
            # with single runs to rounding, not to the bit.
            np.testing.assert_allclose(
                np.asarray(batched[5].output_min[r]),
                _losses(single),
                rtol=1e-6,
                atol=1e-12,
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


def test_history_length_changes_the_run():
    with jax.enable_x64(True):
        params = jnp.asarray(_x0(10))[None]
        default = _losses(_run(_build(_ellipsoid, 10), 60, params))
        short = _losses(
            _run(
                _build(_ellipsoid, 10, limited_memory_max_history=2),
                60,
                params,
            )
        )
    assert not np.array_equal(default, short)


@pytest.mark.parametrize(
    ("hp", "match"),
    [
        ({"hessian": "bfgs"}, "Unknown ipopt hessian"),
        (
            {"hessian": "exact", "limited_memory_max_history": 4},
            "does not use it",
        ),
        ({"limited_memory_max_history": 0}, "max_history >= 1"),
    ],
)
def test_refuses_bad_settings(hp, match):
    with pytest.raises(ValueError, match=match):
        _build(_sphere, 3, **hp)


# =============================================================================
#                                                   5. registry and fallbacks


def test_registered_and_switchable():
    assert optimizers["ipopt"].func is ipopt_update
    assert "ipopt" not in PLAIN_RUN_OPTIMIZERS
    assert constraint_handling("ipopt") == "general"


def test_without_a_box_it_runs_the_port():
    update_class = _build(_sphere, 3)
    assert not isinstance(update_class, ScipyUpdateClass)
    assert update_class.family == FAMILY_GRADIENT
    assert update_class.popsize == 1


@pytest.mark.parametrize("hessian", HESSIANS)
def test_a_box_keeps_ipopt_through_casadi(hessian):
    update_class = _build(_sphere, 3, bounded=(-1.0, 1.0), hessian=hessian)
    assert isinstance(update_class, ScipyUpdateClass)


def test_a_stochastic_loss_with_an_exact_hessian_keeps_casadi():
    def noisy(x, *, key, **_):
        return jnp.sum(x * x) * (1.0 + 0.1 * jr.normal(key))

    update_class = optimizer_mapping("ipopt")(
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
        OptimizationStep(optimizer="ipopt", hyperparameters=hp),
        **quadratic_problem(jnp.zeros(dim), loss_fn, pass_rng),
    )


def _drive(parts, loss_fn, x0, n):
    """Step the parts as a switching loop does."""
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
