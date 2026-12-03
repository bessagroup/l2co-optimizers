"""The search scale per generation in the run history.

With ``UpdateClass.record_step_size`` set, the run loops read the
optimizer's scale off its state after every step, through the same
``transfer_read_fn`` a switch uses, and store it in
``HistoryState.step_size``. Without it the history keeps its structure:
``step_size`` stays ``None``.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from l2co_optimizers import (
    BatchState,
    HistoryState,
    UpdateClass,
    optimizer_mapping,
)

from .toy_problems import _sphere, quadratic_problem

DIM = 4
N_ITERATIONS = 6
N_REALIZATIONS = 3


def _loss(x, **_):
    return _sphere(x)


def _build(name, hyperparameters, *, record=True, stop_fn=None):
    update_class = optimizer_mapping(name)(
        **hyperparameters,
        **quadratic_problem(jnp.zeros(DIM), _loss),
        opt_hash=7,
        bounded=(None, None),
        stop_fn=stop_fn,
    )
    return update_class.with_record_step_size(record)


def _batch_inputs(update_class: UpdateClass, key, n_iterations=N_ITERATIONS):
    init_key, params_key = jr.split(key)
    keys = jr.split(init_key, N_REALIZATIONS)
    batch_state = BatchState.init(dataset={}, batch_size=None, key=key)
    params = jr.normal(params_key, (N_REALIZATIONS, update_class.popsize, DIM))
    opt_state = eqx.filter_vmap(
        update_class.init_state, in_axes=(0, None, None, 0)
    )(params, batch_state, {}, keys)
    return dict(
        opt_state=opt_state,
        params=params,
        batch_state=batch_state,
        dataset={},
        key=keys,
        n_iterations=n_iterations,
        verbose=False,
    )


def _single_inputs(update_class, key, n_iterations=N_ITERATIONS):
    inputs = _batch_inputs(update_class, key, n_iterations)
    return {
        **inputs,
        "opt_state": jax.tree.map(lambda x: x[0], inputs["opt_state"]),
        "params": inputs["params"][0],
        "key": inputs["key"][0],
    }


def _read(update_class, opt_state):
    sigma, conf = update_class.transfer_read_fn(opt_state)
    assert float(conf) > 0.0
    return float(sigma)


_DISTRIBUTION = [
    ("sepcmaes", {"popsize": 6, "std_init": 2.0}),
    ("crfmnes", {"popsize": 6, "std_init": 2.0}),
]
_DIST_IDS = [name for name, _ in _DISTRIBUTION]


#                                                              HistoryState
# =============================================================================


def test_history_state_has_no_step_size_by_default():
    assert HistoryState.init(max_iterations=5).step_size is None
    reduced = HistoryState.from_reduced(
        jnp.ones(3),
        jnp.ones(3),
        jnp.zeros(3),
        jnp.ones(3, int),
        jnp.ones(3, int),
        jnp.ones(3, int),
    )
    assert reduced.step_size is None


def test_add_fills_a_part_without_step_size_with_nan():
    part = HistoryState.from_reduced(
        jnp.array([3.0, 2.0]),
        jnp.ones(2),
        jnp.zeros(2),
        jnp.ones(2, int),
        jnp.ones(2, int),
        jnp.ones(2, int),
        step_size=jnp.array([0.5, 0.25]),
    )
    buffer = HistoryState.init(max_iterations=5)
    first = HistoryState.from_reduced(
        jnp.array([4.0]),
        jnp.ones(1),
        jnp.zeros(1),
        jnp.ones(1, int),
        jnp.ones(1, int),
        jnp.ones(1, int),
    )
    out = buffer.add(first).add(part)
    np.testing.assert_array_equal(
        np.asarray(out.step_size)[:3], [np.nan, 0.5, 0.25]
    )
    assert buffer.add(first).step_size is None


#                                                                 Run loops
# =============================================================================


@pytest.mark.parametrize("name, hyperparameters", _DISTRIBUTION, ids=_DIST_IDS)
def test_run_records_the_reader_after_every_step(name, hyperparameters):
    """The last entry is the reader on the returned state, and every
    prefix run ends on the matching entry of the full run."""
    update_class = _build(name, hyperparameters)
    full = update_class.run(**_single_inputs(update_class, jr.key(0)))
    step_size = np.asarray(full[-1].step_size)
    assert step_size.shape == (N_ITERATIONS,)
    assert np.all(np.isfinite(step_size)) and np.all(step_size > 0)
    np.testing.assert_allclose(
        step_size[-1], _read(update_class, full[3]), rtol=1e-6
    )
    short = update_class.run(**_single_inputs(update_class, jr.key(0), 2))
    np.testing.assert_allclose(
        np.asarray(short[-1].step_size), step_size[:2], rtol=1e-6
    )


def test_sepcmaes_step_size_is_std_times_rms_of_sqrt_c():
    """The unit: Sep-CMA-ES reports ``std * sqrt(mean(C))``."""
    update_class = _build(*_DISTRIBUTION[0])
    result = update_class.run(**_single_inputs(update_class, jr.key(1)))
    state = result[3]
    expected = float(state.std) * float(jnp.sqrt(jnp.mean(state.C)))
    np.testing.assert_allclose(
        float(result[-1].step_size[-1]), expected, rtol=1e-6
    )


@pytest.mark.parametrize("name, hyperparameters", _DISTRIBUTION, ids=_DIST_IDS)
def test_batch_run_records_per_realization(name, hyperparameters):
    update_class = _build(name, hyperparameters)
    result = update_class.batch_run(**_batch_inputs(update_class, jr.key(2)))
    step_size = np.asarray(result[-1].step_size)
    assert step_size.shape == (N_REALIZATIONS, N_ITERATIONS)
    for r in range(N_REALIZATIONS):
        state = jax.tree.map(lambda x, r=r: x[r], result[3])
        np.testing.assert_allclose(
            step_size[r, -1], _read(update_class, state), rtol=1e-6
        )


@pytest.mark.parametrize(
    "name, hyperparameters",
    [("adam", {"learning_rate": 0.05}), *_DISTRIBUTION],
    ids=["adam", *_DIST_IDS],
)
def test_without_the_flag_nothing_changes(name, hyperparameters):
    plain = _build(name, hyperparameters, record=False)
    recorded = _build(name, hyperparameters)
    a = plain.batch_run(**_batch_inputs(plain, jr.key(3)))
    b = recorded.batch_run(**_batch_inputs(recorded, jr.key(3)))
    assert a[-1].step_size is None
    for field in ("output_min", "output_mean", "fevals", "update_step"):
        np.testing.assert_array_equal(
            np.asarray(getattr(a[-1], field)),
            np.asarray(getattr(b[-1], field)),
        )


def test_skipped_steps_record_nan():
    def always_stop(recent_history, opt_state):
        return jnp.array(True)

    update_class = _build(*_DISTRIBUTION[0], stop_fn=always_stop)
    result = update_class.run(**_single_inputs(update_class, jr.key(4)))
    assert np.all(np.isnan(np.asarray(result[-1].step_size)))


def test_an_optimizer_without_a_reader_records_nan():
    update_class = _build("randomsearch", {"sampler": "normal", "popsize": 3})
    assert update_class.transfer_read_fn is None
    result = update_class.batch_run(**_batch_inputs(update_class, jr.key(5)))
    step_size = np.asarray(result[-1].step_size)
    assert step_size.shape == (N_REALIZATIONS, N_ITERATIONS)
    assert np.all(np.isnan(step_size))
