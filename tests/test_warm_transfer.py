"""The ``warm`` transfer state (ADR 0016).

A ``warm`` switch hands the incoming optimizer more than a point and a
scale: the gradient at the point handed over, an archive of evaluated points
and the last secant pair. These tests pin:

* the **bundle**: the new slots default to absence, in the structure of
  ``x``, and the ``full`` writers ignore them;
* the **checks**: each rejected value in ADR 0016's table becomes
  absence, and sigma is clamped around the receiver's init scale;
* the **contract**: every switchable registry entry has a ``warm``
  writer on both construction paths, and one ``warm`` switch with any
  rejected value keeps its state's structure, keeps it finite and takes
  the documented fallback;
* the **class-specific writers**: each uses its slots as ADR 0016 says.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

# Third-party
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

# Local
from l2co_optimizers import (
    CONF_ABSENT,
    CONF_EXACT,
    PLAIN_RUN_OPTIMIZERS,
    GradientParts,
    OptimizationStep,
    TransferBundle,
    clamp_warm_sigma,
    optimizer_parts,
    sanitize_warm_bundle,
    warm_init_scale,
    warm_inverse_curvature,
    warm_population,
)
from l2co_optimizers import optimizers as REGISTRY
from l2co_optimizers._src.optimistix_implementations import (
    read_inverse_hessian,
)
from l2co_optimizers._src.warm_transfer import (
    build_warm_write_fn,
    warm_inverse_hessian,
)

from .toy_problems import sphere_problem

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

DIM = 6
K = 8
S0 = 0.5
SWITCHABLE = sorted(set(REGISTRY) - set(PLAIN_RUN_OPTIMIZERS))


@pytest.fixture(scope="module")
def problem():
    return sphere_problem(DIM)


def _bundle(k: int = K, **overrides) -> TransferBundle:
    """A bundle with every slot usable, around ``x = 0.3``."""
    x = jnp.full(DIM, 0.3)
    archive_x = x + 0.1 * jr.normal(jr.key(1), (k, DIM))
    fields = {
        "x": x,
        "f": jnp.sum((x - 0.5) ** 2),
        "sigma": jnp.asarray(0.2),
        "conf_sigma": jnp.asarray(CONF_EXACT),
        "moves_iterate": jnp.asarray(True),
        "g_best": 2.0 * (x - 0.5),
        "archive_x": archive_x,
        "archive_f": jnp.sum((archive_x - 0.5) ** 2, axis=1),
        "archive_g": 2.0 * (archive_x - 0.5),
        "last_step": jnp.full(DIM, 0.1),
        "last_grad_change": jnp.full(DIM, 0.2),
    }
    fields.update(overrides)
    return TransferBundle(**fields)


def _mixed(value=jnp.nan):
    return jnp.full(DIM, 0.4).at[2].set(value)


#: Each rejected value of ADR 0016's table, with the bundle whose write it
#: must equal: the documented fallback.
REJECTED = {
    "nan_x": (
        {"x": _mixed()},
        {"x": _mixed(), "moves_iterate": jnp.asarray(False)},
    ),
    "inf_x": (
        {"x": _mixed(jnp.inf)},
        {"x": _mixed(jnp.inf), "moves_iterate": jnp.asarray(False)},
    ),
    "nan_f": (
        {"f": jnp.asarray(jnp.nan)},
        {"f": jnp.asarray(jnp.nan), "moves_iterate": jnp.asarray(False)},
    ),
    "mixed_nan_g": (
        {"g_best": _mixed()},
        {"g_best": jnp.full(DIM, jnp.nan)},
    ),
    "inf_g": (
        {"g_best": _mixed(jnp.inf)},
        {"g_best": jnp.full(DIM, jnp.nan)},
    ),
    "sigma_0": (
        {"sigma": jnp.asarray(0.0)},
        {"sigma": jnp.asarray(0.0), "conf_sigma": jnp.asarray(CONF_ABSENT)},
    ),
    "sigma_nan": (
        {"sigma": jnp.asarray(jnp.nan)},
        {"sigma": jnp.asarray(0.0), "conf_sigma": jnp.asarray(CONF_ABSENT)},
    ),
    "sigma_negative": (
        {"sigma": jnp.asarray(-1.0)},
        {"sigma": jnp.asarray(0.0), "conf_sigma": jnp.asarray(CONF_ABSENT)},
    ),
    "sigma_tiny": (
        {"sigma": jnp.asarray(1e-32)},
        {"sigma": jnp.asarray(S0 / 100.0)},
    ),
    "sigma_huge": (
        {"sigma": jnp.asarray(1e10)},
        {"sigma": jnp.asarray(S0 * 100.0)},
    ),
    "conf_ignored": (
        {"conf_sigma": jnp.asarray(CONF_ABSENT)},
        {},
    ),
    "archive_bad_rows": (
        {
            "archive_x": _bundle().archive_x.at[1, 0].set(jnp.inf),
            "archive_f": _bundle().archive_f.at[3].set(jnp.nan),
        },
        {
            "archive_x": _bundle().archive_x.at[1].set(jnp.nan),
            "archive_f": _bundle()
            .archive_f.at[1]
            .set(jnp.nan)
            .at[3]
            .set(jnp.nan),
        },
    ),
    "pair_negative_curvature": (
        {"last_grad_change": jnp.full(DIM, -0.2)},
        {
            "last_step": jnp.full(DIM, jnp.nan),
            "last_grad_change": jnp.full(DIM, jnp.nan),
        },
    ),
    "pair_zero_step": (
        {"last_step": jnp.zeros(DIM)},
        {
            "last_step": jnp.full(DIM, jnp.nan),
            "last_grad_change": jnp.full(DIM, jnp.nan),
        },
    ),
}


#                                                                 Helpers
# =============================================================================


def _built(problem, name):
    """The registry entry and its parts, built from the same step."""
    for hyperparameters in ({}, {"learning_rate": 1e-2}):
        try:
            update_class = REGISTRY[name](
                **problem,
                opt_hash=0,
                bounded=(None, None),
                stop_fn=None,
                **hyperparameters,
            )
            parts = optimizer_parts(
                OptimizationStep(
                    optimizer=name, hyperparameters=hyperparameters
                ),
                model=problem["model"],
                loss_fn=problem["loss_fn"],
                pass_rng=problem["pass_rng"],
            )
            return update_class, parts
        except TypeError:
            continue
    pytest.skip(f"{name} cannot be built with or without a learning rate")


def _states(problem, name):
    """``(warm_write_fn, state)`` for each construction path."""
    update_class, parts = _built(problem, name)
    x0 = jnp.full(DIM, 0.1)
    out = []
    if update_class.warm_write_fn is not None:
        state = update_class.init_fn(
            jnp.broadcast_to(x0, (update_class.popsize, DIM)), jr.key(0)
        )
        out.append(("update_class", update_class.warm_write_fn, state))
    if isinstance(parts, GradientParts):
        if parts.popsize > 1:
            state = parts.transform.init(
                jnp.broadcast_to(x0, (parts.popsize, DIM))
            )
        else:
            state = parts.transform.init(x0)
    else:
        state = parts.init_fn(x0, jr.key(0))
    out.append(("parts", parts.warm_write_fn, state))
    return out


def _float_leaves(tree):
    return [
        jnp.asarray(leaf)
        for leaf in jax.tree.leaves(tree)
        if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating)
    ]


def _assert_same_layout(before, after, label):
    assert jax.tree.structure(before) == jax.tree.structure(after), label
    for a, b in zip(
        jax.tree.leaves(before), jax.tree.leaves(after), strict=True
    ):
        assert jnp.shape(a) == jnp.shape(b), label
        assert jnp.asarray(a).dtype == jnp.asarray(b).dtype, label


def _assert_finite_where_it_was(before, after, label):
    """No NaN enters the state, and a finite entry stays finite.

    An init state may hold ``+inf`` (an evosax fitness, a best loss) or
    NaN (an evosax best point) as "nothing measured yet"; an entry that
    was not finite before may stay so. A filled population row has
    fitness ``+inf`` by design.
    """
    for a, b in zip(_float_leaves(before), _float_leaves(after), strict=True):
        new_nan = jnp.isnan(b) & ~jnp.isnan(a)
        assert not bool(jnp.any(new_nan)), label
        lost = jnp.isfinite(a) & ~jnp.isfinite(b) & ~jnp.isposinf(b)
        assert not bool(jnp.any(lost)), label


def _plain(leaf):
    leaf = jnp.asarray(leaf)
    if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        return np.asarray(jax.random.key_data(leaf))
    return np.asarray(leaf)


def _assert_equal(a, b, label):
    for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(_plain(u), _plain(v), err_msg=label)


#                                                                  Bundle
# =============================================================================


class TestBundle:
    def test_new_slots_default_to_absence(self):
        bundle = TransferBundle.absent(jnp.zeros(DIM), jnp.asarray(1.0))
        assert bundle.g_best.shape == (DIM,)
        assert bool(jnp.all(jnp.isnan(bundle.g_best)))
        assert bundle.archive_x.shape == (0, DIM)
        assert bundle.archive_f.shape == (0,)
        assert bundle.archive_g.shape == (0, DIM)
        assert bool(jnp.all(jnp.isnan(bundle.last_step)))
        assert bool(jnp.all(jnp.isnan(bundle.last_grad_change)))

    def test_defaults_follow_a_pytree_x(self):
        x = {"a": jnp.zeros(2), "b": jnp.zeros((3, 2))}
        bundle = TransferBundle.absent(x, jnp.asarray(1.0))
        assert bundle.g_best["b"].shape == (3, 2)
        assert bundle.archive_x["b"].shape == (0, 3, 2)

    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_full_writers_ignore_the_warm_slots(self, problem, name):
        update_class, parts = _built(problem, name)
        bare = _bundle()
        bare = TransferBundle(
            x=bare.x,
            f=bare.f,
            sigma=bare.sigma,
            conf_sigma=bare.conf_sigma,
        )
        for _, _, state in _states(problem, name):
            write = (
                parts.transfer_write_fn
                if update_class.transfer_write_fn is None
                else update_class.transfer_write_fn
            )
            if write is None:
                continue
            try:
                ours = write(_bundle(), state)
            except Exception:
                # The UpdateClass writer on a parts state (or the
                # reverse) need not apply; each path is checked with
                # its own writer below.
                continue
            _assert_equal(ours, write(bare, state), name)


#                                                                  Checks
# =============================================================================


class TestSanitize:
    def test_a_usable_bundle_passes(self):
        clean = sanitize_warm_bundle(_bundle(), S0)
        assert bool(clean.moves_iterate)
        assert float(clean.conf_sigma) == CONF_EXACT
        assert bool(jnp.all(jnp.isfinite(clean.g_best)))
        assert bool(jnp.all(jnp.isfinite(clean.archive_x)))
        assert bool(jnp.all(jnp.isfinite(clean.last_step)))

    @pytest.mark.parametrize("value", [jnp.nan, jnp.inf, -jnp.inf])
    def test_a_non_finite_location_does_not_move(self, value):
        clean = sanitize_warm_bundle(_bundle(x=_mixed(value)), S0)
        assert not bool(clean.moves_iterate)

    @pytest.mark.parametrize(
        ("sigma", "expected"),
        [
            (0.2, 0.2),
            (1e-32, S0 / 100),
            (1e10, S0 * 100),
            (0.0, 0.0),
            (-1.0, 0.0),
            (jnp.nan, 0.0),
            (jnp.inf, 0.0),
        ],
    )
    def test_sigma_is_clamped_or_absent(self, sigma, expected):
        value, usable = clamp_warm_sigma(jnp.asarray(sigma), S0)
        np.testing.assert_allclose(float(value), expected, rtol=1e-6)
        assert bool(usable) == (expected > 0)

    def test_no_clamp_without_an_init_scale(self):
        value, usable = clamp_warm_sigma(jnp.asarray(1e-32), jnp.nan)
        assert float(value) == pytest.approx(1e-32) and bool(usable)

    def test_all_zero_gradient_is_a_gradient(self):
        clean = sanitize_warm_bundle(_bundle(g_best=jnp.zeros(DIM)), S0)
        assert bool(jnp.all(clean.g_best == 0.0))

    def test_a_bad_row_is_dropped_whole(self):
        bundle = _bundle(archive_f=_bundle().archive_f.at[2].set(jnp.inf))
        clean = sanitize_warm_bundle(bundle, S0)
        assert bool(jnp.all(jnp.isnan(clean.archive_x[2])))
        assert bool(jnp.all(jnp.isnan(clean.archive_g[2])))
        assert bool(jnp.all(jnp.isfinite(clean.archive_x[3])))

    def test_a_bad_row_gradient_keeps_its_point(self):
        bundle = _bundle(archive_g=_bundle().archive_g.at[2, 1].set(jnp.nan))
        clean = sanitize_warm_bundle(bundle, S0)
        assert bool(jnp.all(jnp.isfinite(clean.archive_x[2])))
        assert bool(jnp.all(jnp.isnan(clean.archive_g[2])))

    def test_sanitizing_twice_changes_nothing(self):
        once = sanitize_warm_bundle(_bundle(sigma=jnp.asarray(1e-32)), S0)
        _assert_equal(once, sanitize_warm_bundle(once, S0), "idempotent")


class TestInitScale:
    def test_the_receivers_own_reader(self):
        def read(state):
            return jnp.asarray(0.7), jnp.asarray(CONF_EXACT)

        assert float(warm_init_scale(read, None, 0.1)) == pytest.approx(0.7)

    def test_the_sampler_scale_when_the_reader_reports_nothing(self):
        def read(state):
            return jnp.asarray(0.0), jnp.asarray(CONF_ABSENT)

        assert float(warm_init_scale(read, None, 0.1)) == pytest.approx(0.1)
        assert float(warm_init_scale(None, None, 0.1)) == pytest.approx(0.1)

    @pytest.mark.parametrize("name", ["turbo", "rbftrustregion"])
    def test_a_full_trust_region_model_holds_x(self, problem, name):
        for _path, write, state in _states(problem, name):
            capacity = state.archive.shape[0]
            bundle = _bundle(k=capacity + 3, f=jnp.asarray(100.0))
            got = write(bundle, state, jr.key(5), S0)
            held = jnp.all(got.archive == bundle.x, axis=1)
            assert int(jnp.sum(held)) == 1
            assert float(got.archive_fitness[jnp.argmax(held)]) == 100.0
            np.testing.assert_allclose(got.center, bundle.x)
            assert float(got.center_fitness) == 100.0


class TestIncumbentWriters:
    """A better record from an older place does not pull the search back."""

    @pytest.mark.parametrize("name", ["gradientlessdescent", "hillclimbing"])
    def test_a_returning_receiver_stays_at_x(self, problem, name):
        _, parts = _built(problem, name)
        state = parts.init_fn(jnp.full(DIM, 0.1), jr.key(0))
        old = jnp.full(DIM, 50.0)
        state = state.replace(
            mean=old,
            best_solution_shaped=old,
            best_fitness_shaped=jnp.asarray(-1.0),
        )
        bundle = _bundle()
        state = parts.warm_write_fn(bundle, state, jr.key(1), S0)
        rows, state = parts.ask_fn(bundle.x, state, jr.key(2))
        losses = jnp.sum((rows - 0.5) ** 2, axis=1)
        state = parts.tell_fn(state, rows, losses, jr.key(3))
        assert float(jnp.max(jnp.abs(state.mean - bundle.x))) < 10.0

    @pytest.mark.parametrize(
        ("name", "field"),
        [
            ("gradientlessdescent", "best_fitness_shaped"),
            ("hillclimbing", "best_fitness_shaped"),
            ("iamalgamfull", "best_fitness_shaped"),
            ("iamalgamunivariate", "best_fitness_shaped"),
            ("simulatedannealing", "fitness"),
        ],
    )
    def test_the_record_moves_on_a_jump_only(self, problem, name, field):
        for _path, write, state in _states(problem, name):
            bundle = _bundle()
            state = state.replace(**{field: jnp.asarray(-1.0)})
            got = write(bundle, state, jr.key(5), S0)
            np.testing.assert_allclose(getattr(got, field), bundle.f)
            still = _bundle(moves_iterate=jnp.asarray(False))
            got = write(still, state, jr.key(5), S0)
            assert float(getattr(got, field)) == -1.0


class TestInverseCurvature:
    def test_the_pair_comes_first(self):
        h0, ok = warm_inverse_curvature(sanitize_warm_bundle(_bundle(), S0))
        # s'y / y'y with s = 0.1, y = 0.2 everywhere.
        assert bool(ok)
        np.testing.assert_allclose(float(h0), 0.5, rtol=1e-6)

    def test_then_the_archive_gap(self):
        nan = jnp.full(DIM, jnp.nan)
        # x is the best point here, so the gap is the one above f.
        bundle = _bundle(
            last_step=nan, last_grad_change=nan, f=jnp.asarray(0.0)
        )
        clean = sanitize_warm_bundle(bundle, S0)
        h0, ok = warm_inverse_curvature(clean)
        gaps = clean.archive_f - clean.f
        mean_gap = float(jnp.mean(gaps[gaps > 0]))
        assert bool(ok)
        np.testing.assert_allclose(
            float(h0), 0.2**2 * DIM / (2 * mean_gap), rtol=1e-6
        )

    def test_the_gap_is_measured_from_the_lowest_loss(self):
        # x is the last point: here all but one archive row beat it.
        nan = jnp.full(DIM, jnp.nan)
        archive_f = jnp.arange(1.0, K + 1.0)
        clean = sanitize_warm_bundle(
            _bundle(
                last_step=nan,
                last_grad_change=nan,
                f=jnp.asarray(K - 0.5),
                archive_f=archive_f,
            ),
            S0,
        )
        h0, ok = warm_inverse_curvature(clean)
        assert bool(ok)
        mean_gap = float(jnp.mean(archive_f[1:] - 1.0))
        np.testing.assert_allclose(
            float(h0), 0.2**2 * DIM / (2 * mean_gap), rtol=1e-6
        )

    def test_then_the_first_step(self):
        nan = jnp.full(DIM, jnp.nan)
        bundle = _bundle(k=0, last_step=nan, last_grad_change=nan)
        clean = sanitize_warm_bundle(bundle, S0)
        h0, ok = warm_inverse_curvature(clean)
        rms_g = float(jnp.sqrt(jnp.mean(clean.g_best**2)))
        assert bool(ok)
        np.testing.assert_allclose(float(h0), 0.2 / rms_g, rtol=1e-6)


#                                                                Contract
# =============================================================================


class TestContract:
    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_every_switchable_entry_has_a_warm_writer(self, problem, name):
        update_class, parts = _built(problem, name)
        assert parts.warm_write_fn is not None, name
        # Random search's UpdateClass carries no transfer ports at all.
        assert (update_class.warm_write_fn is None) == (
            update_class.transfer_write_fn is None
        ), name

    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_one_warm_switch_with_every_rejected_value(self, problem, name):
        key = jr.key(3)
        for path, write, state in _states(problem, name):
            label = f"{name} ({path})"
            good = write(_bundle(), state, key, S0)
            _assert_same_layout(state, good, label)
            _assert_finite_where_it_was(state, good, label)
            for case, (rejected, fallback) in REJECTED.items():
                got = write(_bundle(**rejected), state, key, S0)
                _assert_same_layout(state, got, f"{label}: {case}")
                _assert_finite_where_it_was(state, got, f"{label}: {case}")
                want = write(_bundle(**fallback), state, key, S0)
                _assert_equal(got, want, f"{label}: {case}")

    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_an_empty_archive_is_all_nan_rows(self, problem, name):
        key = jr.key(3)
        nan_rows = {
            "archive_x": jnp.full((K, DIM), jnp.nan),
            "archive_f": jnp.full((K,), jnp.nan),
            "archive_g": jnp.full((K, DIM), jnp.nan),
        }
        for path, write, state in _states(problem, name):
            got = write(_bundle(k=0), state, key, S0)
            _assert_finite_where_it_was(state, got, f"{name} ({path})")
            _assert_equal(
                got,
                write(_bundle(**nan_rows), state, key, S0),
                f"{name} ({path})",
            )

    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_a_written_state_steps(self, problem, name):
        update_class, _ = _built(problem, name)
        if update_class.warm_write_fn is None:
            pytest.skip("no transfer ports on this path")
        x0 = jnp.broadcast_to(jnp.full(DIM, 0.1), (update_class.popsize, DIM))
        state = update_class.init_fn(x0, jr.key(0))
        state = update_class.warm_write_fn(_bundle(), state, jr.key(1), S0)
        params = jnp.broadcast_to(_bundle().x, x0.shape)
        sample = {}
        (params, state, _), history = update_class.step_fn(
            (params, state, jr.key(2)), sample
        )
        assert bool(jnp.all(jnp.isfinite(params))), name


#                                                   Class-specific writers
# =============================================================================


def _write(problem, name, bundle=None, path="parts"):
    for got_path, write, state in _states(problem, name):
        if got_path == path:
            return state, write(bundle or _bundle(), state, jr.key(4), S0)
    raise AssertionError(path)


class TestGradientWriters:
    @pytest.mark.parametrize("name", ["adam", "adamw", "amsgrad", "adamax"])
    def test_adam_moments_read_back_as_sigma(self, problem, name):
        update_class, parts = _built(problem, name)
        _, state = _write(problem, name)
        sigma, _ = parts.transfer_read_fn(state)
        np.testing.assert_allclose(float(sigma), 0.2, rtol=1e-3)

    def test_adam_resets_without_a_gradient(self, problem):
        _, state = _write(
            problem, "adam", _bundle(g_best=jnp.full(DIM, jnp.nan))
        )
        assert int(optax.tree.get(state, "count")) == 0
        assert bool(jnp.all(optax.tree.get(state, "mu") == 0.0))
        assert bool(jnp.all(optax.tree.get(state, "nu") == 0.0))

    def test_adam_keeps_its_moments_without_a_jump(self, problem):
        before, after = _write(
            problem, "adam", _bundle(moves_iterate=jnp.asarray(False))
        )
        _assert_equal(
            optax.tree.get(before, "mu"), optax.tree.get(after, "mu"), "mu"
        )

    def test_rmsprop_second_moment(self, problem):
        update_class, parts = _built(problem, "rmsprop")
        _, state = _write(problem, "rmsprop")
        lr = 1e-2
        g = _bundle().g_best
        np.testing.assert_allclose(
            np.asarray(optax.tree.get(state, "nu")),
            np.asarray((lr * jnp.abs(g) / 0.2) ** 2),
            rtol=1e-5,
        )

    def test_rprop_first_step_descends(self, problem):
        _, parts = _built(problem, "rprop")
        _, state = _write(problem, "rprop")
        g = _bundle().g_best
        updates, _ = parts.transform.update(g, state, _bundle().x)
        assert float(jnp.dot(updates, g)) < 0.0
        np.testing.assert_allclose(
            float(jnp.sqrt(jnp.mean(updates**2))), 0.2, rtol=1e-5
        )

    def test_momentum_resets_on_a_jump_only(self, problem):
        name = "sgd"
        hyper = {"learning_rate": 1e-2, "momentum": 0.9}
        parts = optimizer_parts(
            OptimizationStep(optimizer=name, hyperparameters=hyper),
            **problem,
        )
        state = parts.transform.init(jnp.zeros(DIM))
        state = optax.tree.set(state, trace=jnp.ones(DIM))
        moved = parts.warm_write_fn(_bundle(), state, jr.key(0), S0)
        assert bool(jnp.all(optax.tree.get(moved, "trace") == 0.0))
        kept = parts.warm_write_fn(
            _bundle(moves_iterate=jnp.asarray(False)), state, jr.key(0), S0
        )
        assert bool(jnp.all(optax.tree.get(kept, "trace") != 0.0))

    def test_lars_trace_is_measured_without_the_rate(self):
        # LARS scales by the learning rate before its trace, so the trace
        # is the step: a write without a jump must leave it at RMS sigma.
        write = build_warm_write_fn(
            "lars", "gradient", {"learning_rate": 1e-2}
        )
        state = optax.lars(1e-2).init(jnp.zeros(DIM))
        state = optax.tree.set(state, trace=jnp.full(DIM, 0.05))
        written = write(
            _bundle(moves_iterate=jnp.asarray(False)), state, jr.key(0), S0
        )
        trace = optax.tree.get(written, "trace")
        np.testing.assert_allclose(
            float(jnp.sqrt(jnp.mean(trace**2))), 0.2, rtol=1e-6
        )


class TestQuasiNewtonWriters:
    def test_lbfgs_stores_the_pair_on_its_first_update(self, problem):
        _, parts = _built(problem, "lbfgs")
        bundle = _bundle()
        _, state = _write(problem, "lbfgs", bundle)
        lbfgs = state[0]
        assert int(lbfgs.count) == 1
        # The first update at x with gradient g_best forms (s, y).
        diff_params = bundle.x - lbfgs.params
        diff_updates = bundle.g_best - lbfgs.updates
        np.testing.assert_allclose(diff_params, bundle.last_step, rtol=1e-6)
        np.testing.assert_allclose(
            diff_updates, bundle.last_grad_change, rtol=1e-6
        )
        assert (
            float(jnp.max(jnp.abs(optax.tree.get(state, "first_step_scale"))))
            == 0.0
        )

    def test_lbfgs_takes_a_first_step_without_a_pair(self, problem):
        nan = jnp.full(DIM, jnp.nan)
        _, state = _write(
            problem,
            "lbfgs",
            _bundle(last_step=nan, last_grad_change=nan),
        )
        assert int(state[0].count) == 0
        np.testing.assert_allclose(
            np.asarray(optax.tree.get(state, "first_step_scale")), 0.2
        )

    @pytest.mark.parametrize("name", ["bfgs", "dfp"])
    def test_bfgs_inverse_hessian(self, problem, name):
        update_class, _ = _built(problem, name)
        _, state = _write(problem, name, path="update_class")
        clean = sanitize_warm_bundle(_bundle(), S0)
        expected, _ = warm_inverse_hessian(clean, DIM, name)
        f_info = state.solver_state.f_info
        operator = getattr(f_info, "hessian_inv", None)
        if operator is not None:
            got = read_inverse_hessian(state)
        else:
            got = jnp.linalg.inv(f_info.hessian.pytree)
        np.testing.assert_allclose(got, expected, rtol=1e-5)

    def test_trustconstr_hessian_and_radius(self, problem):
        _, state = _write(problem, "trustconstr", path="update_class")
        clean = sanitize_warm_bundle(_bundle(), S0)
        H, _ = warm_inverse_hessian(clean, DIM, "bfgs")
        np.testing.assert_allclose(
            state.B, jnp.linalg.inv(H), rtol=1e-4, atol=1e-6
        )
        assert not bool(state.first)
        np.testing.assert_allclose(
            float(state.radius), 0.2 * np.sqrt(DIM), rtol=1e-6
        )

    def test_ipopt_holds_the_pair(self, problem):
        _, state = _write(problem, "ipopt", path="update_class")
        bundle = _bundle()
        assert int(state.k) == 1 and bool(state.have_last)
        np.testing.assert_allclose(state.Sm[0], bundle.last_step, rtol=1e-6)
        np.testing.assert_allclose(state.last_x, bundle.x, rtol=1e-6)

    def test_ipopt_unchanged_without_a_gradient(self, problem):
        before, after = _write(
            problem,
            "ipopt",
            _bundle(g_best=jnp.full(DIM, jnp.nan)),
            path="update_class",
        )
        _assert_equal(before, after, "ipopt")


class TestPopulationWriters:
    def test_population_is_distinct_archive_rows_best_first(self):
        bundle = _bundle()
        # A duplicate of row 0 and of x must not take a second slot.
        archive_x = bundle.archive_x.at[5].set(bundle.archive_x[0])
        archive_x = archive_x.at[6].set(bundle.x)
        archive_f = bundle.archive_f.at[5].set(bundle.archive_f[0])
        archive_f = archive_f.at[6].set(bundle.f)
        bundle = _bundle(archive_x=archive_x, archive_f=archive_f)
        rows, fitness, seeded = warm_population(bundle, 12, jr.key(0), S0)
        # x plus 8 rows, two of them duplicates: 7 distinct.
        assert int(jnp.sum(seeded)) == 7
        assert bool(jnp.all(jnp.diff(fitness[:7]) >= 0.0))
        assert len({tuple(np.asarray(r)) for r in rows[:7]}) == 7
        assert bool(jnp.all(jnp.isposinf(fitness[7:])))
        spread = jnp.sqrt(jnp.mean((rows[7:] - bundle.x) ** 2))
        assert 0.05 < float(spread) < 0.5

    @pytest.mark.parametrize("name", ["differentialevolution", "shade", "pso"])
    def test_writes_the_population(self, problem, name):
        for _path, write, state in _states(problem, name):
            bundle = _bundle()
            got = write(bundle, state, jr.key(5), S0)
            popsize = state.population.shape[0]
            rows, fitness, _ = warm_population(bundle, popsize, jr.key(5), S0)
            np.testing.assert_allclose(got.population, rows, rtol=1e-6)
            np.testing.assert_array_equal(got.fitness, fitness)

    def test_x_keeps_a_row_when_enough_archive_rows_are_better(self):
        # After a stall every archive row beats the last point.
        bundle = _bundle(f=jnp.asarray(100.0))
        rows, fitness, seeded = warm_population(bundle, 4, jr.key(0), S0)
        assert bool(jnp.all(seeded))
        np.testing.assert_array_equal(rows[-1], bundle.x)
        best = jnp.sort(bundle.archive_f)[:3]
        np.testing.assert_array_equal(fitness, jnp.append(best, 100.0))

    @pytest.mark.parametrize("name", ["differentialevolution", "shade", "pso"])
    def test_the_best_record_takes_the_best_row(self, problem, name):
        for _path, write, state in _states(problem, name):
            bundle = _bundle(f=jnp.asarray(100.0))
            got = write(bundle, state, jr.key(5), S0)
            row = int(jnp.argmin(bundle.archive_f))
            np.testing.assert_allclose(got.best_fitness, bundle.archive_f[row])
            np.testing.assert_allclose(
                got.best_solution, bundle.archive_x[row]
            )
            # A better record of the receiver's own stays.
            own = state.replace(best_fitness=jnp.asarray(-1.0))
            got = write(bundle, own, jr.key(5), S0)
            assert float(got.best_fitness) == -1.0

    @pytest.mark.parametrize(
        ("name", "field"),
        [("turbo", "length"), ("rbftrustregion", "radius")],
    )
    def test_trust_region_takes_the_archive(self, problem, name, field):
        for _path, write, state in _states(problem, name):
            bundle = _bundle()
            got = write(bundle, state, jr.key(5), S0)
            np.testing.assert_allclose(float(getattr(got, field)), 0.2)
            np.testing.assert_allclose(got.center, bundle.x)
            held = got.archive[jnp.isfinite(got.archive_fitness)]
            assert held.shape[0] == min(K + 1, got.archive.shape[0])
            assert any(np.allclose(row, bundle.archive_x[0]) for row in held)
