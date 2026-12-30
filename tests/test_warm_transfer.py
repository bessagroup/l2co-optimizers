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
* the **class-specific writers**: each uses its slots as ADRs 0016 and
  0017 say;
* the **unread fields**: what a switch leaves alone changes no proposal.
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
from l2co_optimizers._src.core.secant_pairs import warm_secant_pairs
from l2co_optimizers._src.optimistix_implementations import (
    read_inverse_hessian,
)
from l2co_optimizers._src.scipy_stepped import _lbfgsb_layout, _slsqp_layout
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
        # Not the order of the losses, so the order by time counts.
        "archive_order": jnp.arange(k, dtype=float),
    }
    fields.update(overrides)
    return TransferBundle(**fields)


def _no_gradients(**overrides) -> TransferBundle:
    """A bundle from a run without gradients: a population optimizer's."""
    return _bundle(archive_g=jnp.full((K, DIM), jnp.nan), **overrides)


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
    "mixed_nan_mean": (
        {"mean": _mixed()},
        {"mean": jnp.full(DIM, jnp.nan)},
    ),
    "inf_mean": (
        {"mean": _mixed(jnp.inf)},
        {"mean": jnp.full(DIM, jnp.nan)},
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
        {"sigma": jnp.asarray(S0 * 1e-6)},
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
            (1e-32, S0 * 1e-6),
            (S0 * 1e-4, S0 * 1e-4),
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


MEAN = jnp.full(DIM, 0.45)


class TestMean:
    """A distribution optimizer starts at the sender's mean (ADR 0016)."""

    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_only_a_receiver_with_a_mean_starts_there(self, problem, name):
        """Everything else in the state is as without a mean."""
        for path, write, state in _states(problem, name):
            without = write(_bundle(), state, jr.key(5), S0)
            got = write(_bundle(mean=MEAN), state, jr.key(5), S0)
            # Random search holds an array, and an array has a method `mean`.
            if hasattr(state, "mean") and not callable(state.mean):
                np.testing.assert_allclose(without.mean, _bundle().x)
                np.testing.assert_allclose(got.mean, MEAN)
                got = got.replace(mean=without.mean)
            _assert_equal(got, without, f"{name} {path}")

    @pytest.mark.parametrize("name", ["cmaes", "openes", "hillclimbing"])
    def test_no_mean_without_a_move(self, problem, name):
        for path, write, state in _states(problem, name):
            bundle = _bundle(mean=MEAN, moves_iterate=jnp.asarray(False))
            got = write(bundle, state, jr.key(5), S0)
            _assert_equal(got.mean, state.mean, path)

    @pytest.mark.parametrize("name", ["simulatedannealing", "hillclimbing"])
    def test_a_stored_loss_stays_with_its_point(self, problem, name):
        """Nothing measured the loss at the mean, so none is claimed."""
        for _path, write, state in _states(problem, name):
            bundle = _bundle(mean=MEAN)
            got = write(bundle, state, jr.key(5), S0)
            if name == "simulatedannealing":
                np.testing.assert_allclose(got.fitness, bundle.f)
            else:
                np.testing.assert_allclose(got.best_solution_shaped, bundle.x)
                np.testing.assert_allclose(got.best_fitness_shaped, bundle.f)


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

    @pytest.mark.parametrize("x64", [False, True])
    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_the_smallest_sigma_stays_finite(self, name, x64):
        """A collapsed sender with a steep gradient, in both precisions.

        The writers divide by sigma, or square it: the Adam seed, ``h0``,
        the first line-search length, a covariance.
        """
        with jax.enable_x64(x64):
            toy = sphere_problem(DIM)
            steep = 1e6
            nan = jnp.full(DIM, jnp.nan)
            base = _bundle(
                sigma=jnp.asarray(1e-32),
                f=steep * _bundle().f,
                g_best=steep * _bundle().g_best,
                archive_f=steep * _bundle().archive_f,
                archive_g=steep * _bundle().archive_g,
                last_grad_change=steep * _bundle().last_grad_change,
            )
            no_pair = _bundle(
                sigma=jnp.asarray(1e-32),
                f=base.f,
                g_best=base.g_best,
                archive_f=base.archive_f,
                archive_g=jnp.full((K, DIM), jnp.nan),
                last_step=nan,
                last_grad_change=nan,
            )
            # Without archive losses, ``h0`` is sigma over the gradient.
            no_archive = _bundle(
                k=0,
                sigma=jnp.asarray(1e-32),
                f=base.f,
                g_best=base.g_best,
                last_step=nan,
                last_grad_change=nan,
            )
            for bundle in (base, no_pair, no_archive):
                for path, write, before in _states(toy, name):
                    after = write(bundle, before, jr.key(1), S0)
                    _assert_finite_where_it_was(before, after, path)
                    if path == "parts":
                        continue
                    popsize = _built(toy, name)[0].popsize
                    params = jnp.broadcast_to(bundle.x, (popsize, DIM))
                    (params, _, _), _ = _built(toy, name)[0].step_fn(
                        (params, after, jr.key(2)), {}
                    )
                    assert bool(jnp.all(jnp.isfinite(params))), path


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
    @pytest.mark.parametrize("with_archive", [True, False])
    def test_lbfgs_stores_the_pairs(self, problem, with_archive):
        bundle = _bundle() if with_archive else _no_gradients()
        _, state = _write(problem, "lbfgs", bundle)
        lbfgs = state[0]
        rows = lbfgs.weights_memory.shape[0]
        clean = sanitize_warm_bundle(bundle, S0)
        s, y, count = warm_secant_pairs(clean, rows)
        n = int(count)
        assert n == (K if with_archive else 1)
        assert int(lbfgs.count) == n
        # All but the newest are in the memory, oldest first.
        np.testing.assert_allclose(
            lbfgs.diff_params_memory[: n - 1], s[:-1][: n - 1]
        )
        assert not jnp.any(lbfgs.diff_params_memory[n - 1 :])
        np.testing.assert_allclose(
            lbfgs.weights_memory[: n - 1],
            1.0 / jnp.sum(s * y, axis=1)[: n - 1],
            rtol=1e-6,
        )
        # The first update at x with gradient g_best forms the newest.
        np.testing.assert_allclose(
            bundle.x - lbfgs.params, bundle.last_step, rtol=1e-6
        )
        np.testing.assert_allclose(
            bundle.g_best - lbfgs.updates, bundle.last_grad_change, rtol=1e-6
        )
        scale = optax.tree.get(state, "first_step_scale")
        assert float(jnp.max(jnp.abs(scale))) == 0.0

    def test_lbfgs_steps_with_the_whole_memory(self, problem):
        """The first direction is ``-H g`` with ``H`` from every pair."""
        A = jnp.diag(jnp.linspace(1.0, 20.0, DIM))
        points = jr.normal(jr.key(2), (K, DIM))
        losses = 0.5 * jnp.sum((points @ A) * points, axis=1)
        x = points[jnp.argmin(losses)]
        nan = jnp.full(DIM, jnp.nan)
        bundle = _bundle(
            x=x,
            f=jnp.min(losses),
            g_best=A @ x,
            archive_x=points,
            archive_f=losses,
            archive_g=points @ A,
            last_step=nan,
            last_grad_change=nan,
        )
        _, state = _write(problem, "lbfgs", bundle)
        memory = optax.scale_by_lbfgs(state[0].weights_memory.shape[0])
        got, _ = memory.update(A @ x, state[0], x)
        clean = sanitize_warm_bundle(bundle, S0)
        H, _ = warm_inverse_hessian(clean, "bfgs")
        np.testing.assert_allclose(got, H @ (A @ x), rtol=1e-2, atol=1e-3)

    def test_lbfgs_takes_a_first_step_without_a_pair(self, problem):
        nan = jnp.full(DIM, jnp.nan)
        _, state = _write(
            problem,
            "lbfgs",
            _no_gradients(last_step=nan, last_grad_change=nan),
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
        expected, _ = warm_inverse_hessian(clean, name)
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
        H, _ = warm_inverse_hessian(clean, "bfgs")
        np.testing.assert_allclose(
            state.B, jnp.linalg.inv(H), rtol=1e-4, atol=1e-6
        )
        assert not bool(state.first)
        np.testing.assert_allclose(
            float(state.radius), 0.2 * np.sqrt(DIM), rtol=1e-6
        )

    @pytest.mark.parametrize("name", ["bfgs", "dfp"])
    def test_the_archive_brings_the_inverse_hessian_closer(self, name):
        """More pairs of a quadratic give a better inverse Hessian."""
        A = jnp.diag(jnp.linspace(1.0, 20.0, DIM))
        points = jr.normal(jr.key(2), (K, DIM))
        step = jnp.full(DIM, 0.1)
        fields = {
            "archive_x": points,
            "archive_f": 0.5 * jnp.sum((points @ A) * points, axis=1),
            "last_step": step,
            "last_grad_change": A @ step,
        }
        error = {}
        for label, grads in (
            ("one pair", jnp.full((K, DIM), jnp.nan)),
            ("archive", points @ A),
        ):
            bundle = _bundle(archive_g=grads, **fields)
            H, _ = warm_inverse_hessian(sanitize_warm_bundle(bundle, S0), name)
            # The affine-invariant distance to the inverse of A: zero when
            # they are equal, and every direction counts the same.
            root = jnp.sqrt(A)
            ratios = jnp.linalg.eigvalsh(root @ H @ root)
            error[label] = float(jnp.linalg.norm(jnp.log(ratios)))
        assert error["archive"] < error["one pair"]

    def test_ipopt_holds_the_pairs(self, problem):
        _, state = _write(problem, "ipopt", path="update_class")
        bundle = _bundle()
        rows = state.Sm.shape[0]
        clean = sanitize_warm_bundle(bundle, S0)
        s, y, count = warm_secant_pairs(clean, rows)
        assert int(state.k) == int(count) == min(rows, K)
        assert bool(state.have_last)
        np.testing.assert_allclose(state.Sm, s, rtol=1e-6)
        np.testing.assert_allclose(state.Ym, y, rtol=1e-6)
        np.testing.assert_allclose(
            state.Sm[int(state.k) - 1], bundle.last_step, rtol=1e-6
        )
        np.testing.assert_allclose(state.last_x, bundle.x, rtol=1e-6)

    def test_ipopt_holds_the_own_pair_without_archive_gradients(self, problem):
        _, state = _write(
            problem, "ipopt", _no_gradients(), path="update_class"
        )
        assert int(state.k) == 1
        np.testing.assert_allclose(state.Sm[0], _bundle().last_step, rtol=1e-6)

    def test_ipopt_unchanged_without_a_gradient(self, problem):
        before, after = _write(
            problem,
            "ipopt",
            _bundle(g_best=jnp.full(DIM, jnp.nan)),
            path="update_class",
        )
        _assert_equal(before, after, "ipopt")


def _first_trial(problem, name, bundle):
    """The step to the second point a written solver evaluates."""
    update_class, _ = _built(problem, name)
    _, state = _write(problem, name, bundle, path="update_class")
    params = jnp.broadcast_to(bundle.x, (1, DIM))
    state = eqx.tree_at(
        lambda st: (st.y, st.solver_state.y_eval), state, (bundle.x, bundle.x)
    )
    (_, state, _), _ = update_class.step_fn((params, state, jr.key(2)), {})
    return state.solver_state.y_eval - bundle.x


class TestFirstLength:
    """The first length a line search tries, from sigma (ADR 0017)."""

    @pytest.mark.parametrize("sigma", [0.01, 0.2])
    def test_nonlinearcg_steps_sigma(self, problem, sigma):
        bundle = _bundle(sigma=jnp.asarray(sigma))
        step = _first_trial(problem, "nonlinearcg", bundle)
        np.testing.assert_allclose(
            float(jnp.sqrt(jnp.mean(step**2))), sigma, rtol=1e-5
        )
        assert float(jnp.dot(step, bundle.g_best)) < 0.0

    @pytest.mark.parametrize("name", ["bfgs", "dfp"])
    def test_a_quasi_newton_step_is_at_most_sigma(self, problem, name):
        # On the sphere the whole quasi-Newton step has RMS length 0.2.
        short = _first_trial(problem, name, _bundle(sigma=jnp.asarray(0.01)))
        np.testing.assert_allclose(
            float(jnp.sqrt(jnp.mean(short**2))), 0.01, rtol=1e-4
        )
        whole = _first_trial(problem, name, _bundle(sigma=jnp.asarray(5.0)))
        np.testing.assert_allclose(
            float(jnp.sqrt(jnp.mean(whole**2))), 0.2, rtol=1e-4
        )

    @pytest.mark.parametrize("name", ["bfgs", "dfp", "nonlinearcg"])
    @pytest.mark.parametrize(
        "absent",
        [
            {"sigma": jnp.asarray(0.0)},
            {"g_best": jnp.full(DIM, jnp.nan)},
            {"moves_iterate": jnp.asarray(False)},
        ],
    )
    def test_the_solvers_own_length_without_a_slot(
        self, problem, name, absent
    ):
        before, after = _write(
            problem, name, _bundle(**absent), path="update_class"
        )
        _assert_equal(
            before.solver_state.search_state,
            after.solver_state.search_state,
            name,
        )

    @pytest.mark.parametrize("name", ["bfgs", "dfp", "nonlinearcg"])
    def test_a_search_in_progress_keeps_its_length(self, problem, name):
        for path, write, state in _states(problem, name):
            if path != "update_class":
                continue
            state = eqx.tree_at(
                lambda st: st.solver_state.first_step, state, jnp.array(False)
            )
            after = write(
                _bundle(sigma=jnp.asarray(0.01)), state, jr.key(4), S0
            )
            _assert_equal(
                state.solver_state.search_state,
                after.solver_state.search_state,
                name,
            )


class TestConjugateDirection:
    """The previous direction of ``nonlinearcg`` (ADR 0017)."""

    def test_the_first_step_is_conjugate_to_the_last(self, problem):
        # Along the pair, a conjugate direction does not change the slope:
        # d'y = 0. The step went past the best point, so that g'y > 0:
        # Polak-Ribiere restarts along -g otherwise.
        # The step is not parallel to the gradient, or nothing is left.
        s = -jnp.linspace(0.02, 0.2, DIM)
        y = s * jnp.linspace(3.0, 1.0, DIM)
        bundle = _bundle(last_step=s, last_grad_change=y)
        step = _first_trial(problem, "nonlinearcg", bundle)
        cosine = jnp.dot(step, y) / jnp.linalg.norm(step) / jnp.linalg.norm(y)
        assert abs(float(cosine)) < 1e-5
        assert float(jnp.dot(step, bundle.g_best)) < 0.0

    def test_it_restores_the_direction_after_an_exact_line_search(self):
        A = jnp.diag(jnp.linspace(1.0, 20.0, DIM))
        x0 = jnp.linspace(-1.0, 1.0, DIM)
        g0 = A @ x0
        s = -g0 * jnp.dot(g0, g0) / jnp.dot(g0, A @ g0)
        write = build_warm_write_fn("nonlinearcg", "gradient")
        update_class, _ = _built(sphere_problem(DIM), "nonlinearcg")
        state = update_class.init_fn(jnp.zeros((1, DIM)), jr.key(0))
        bundle = _bundle(
            x=x0 + s, g_best=A @ (x0 + s), last_step=s, last_grad_change=A @ s
        )
        got = write(bundle, state, jr.key(1), S0).solver_state.descent_state
        np.testing.assert_allclose(got.y_diff, -g0, rtol=1e-4)
        np.testing.assert_allclose(got.grad, g0, rtol=1e-4)

    @pytest.mark.parametrize(
        "absent",
        [
            {"last_step": jnp.full(DIM, jnp.nan)},
            {"g_best": jnp.full(DIM, jnp.nan)},
            {"moves_iterate": jnp.asarray(False)},
        ],
    )
    def test_no_direction_without_a_slot(self, problem, absent):
        before, after = _write(
            problem, "nonlinearcg", _bundle(**absent), path="update_class"
        )
        _assert_equal(
            before.solver_state.descent_state,
            after.solver_state.descent_state,
            "nonlinearcg",
        )


class TestUnreadFields:
    """Fields a ``warm`` switch leaves alone, and why it can (ADR 0017).

    Each is recomputed before the receiver's next proposal, or never read
    by it. The test writes a wrong value there and compares proposals.
    """

    @pytest.mark.parametrize(
        ("name", "where"),
        [
            ("bfgs", lambda st: st.solver_state.f_info.grad),
            ("dfp", lambda st: st.solver_state.f_info.grad),
            ("nonlinearcg", lambda st: st.solver_state.f_info.grad),
            ("trustconstr", lambda st: st.ga),
            ("ipopt", lambda st: st.ga),
        ],
    )
    def test_a_stored_gradient_changes_no_proposal(self, problem, name, where):
        update_class, _ = _built(problem, name)
        _, state = _write(problem, name, path="update_class")
        wrong = eqx.tree_at(where, state, jnp.linspace(-3.0, 4.0, DIM))
        self._same_proposals(update_class, state, wrong)

    @pytest.mark.parametrize(
        ("name", "field"),
        [
            # ``wa`` holds S, Y and theta.
            ("lbfgsb", "wa"),
            ("lbfgsb", "g_last"),
            ("slsqp", "buffer"),
            ("slsqp", "g_last"),
        ],
    )
    def test_a_scipy_workspace_changes_no_proposal(self, problem, name, field):
        update_class, _ = _built(problem, name)
        _, state = _write(problem, name, path="update_class")
        layout = (
            _slsqp_layout(DIM)
            if name == "slsqp"
            else next(
                layout
                for m in range(1, 50)
                if (layout := _lbfgsb_layout(DIM, m)).size == state.packed.size
            )
        )
        fields = layout.unpack(np.asarray(state.packed).reshape(-1))
        fields[field] = np.full_like(fields[field], 0.7)
        packed = layout.pack(fields).reshape(state.packed.shape)
        wrong = eqx.tree_at(lambda st: st.packed, state, jnp.asarray(packed))
        self._same_proposals(update_class, state, wrong)

    @staticmethod
    def _same_proposals(update_class, state, wrong, steps=4):
        def run(state):
            params, key = jnp.full((1, DIM), 0.3), jr.key(2)
            seen = []
            for _ in range(steps):
                (params, state, key), history = update_class.step_fn(
                    (params, state, key), {}
                )
                seen.append(np.asarray(history.params))
            return np.stack(seen)

        a, b = run(state), run(wrong)
        assert len(np.unique(a[:, 0], axis=0)) > 1
        np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("name", ["simplega", "diffusionevolution"])
    def test_a_told_population_replaces_the_stored_one(self, problem, name):
        """These two are told a population before they first propose."""
        _, parts = _built(problem, name)
        assert not parts.own_ask
        _, state = _write(problem, name)
        rows, losses, _ = warm_population(
            _bundle(), state.population.shape[0], jr.key(5), S0
        )
        told = parts.tell_fn(state, rows, losses, jr.key(6))
        other = state.replace(
            population=jnp.full_like(state.population, 7.0),
            fitness=jnp.zeros_like(state.fitness),
        )
        other = parts.tell_fn(other, rows, losses, jr.key(6))
        _assert_equal(told, other, name)


class TestPopulationWriters:
    @pytest.mark.parametrize("name", ["mr15ga", "samrga", "gesmrga"])
    def test_parents_are_archive_rows_with_their_own_loss(self, problem, name):
        bundle = _bundle()
        points = jnp.concatenate([bundle.x[None], bundle.archive_x])
        losses = jnp.append(bundle.f, bundle.archive_f)
        order = jnp.argsort(losses)
        for path, write, state in _states(problem, name):
            got = write(bundle, state, jr.key(5), S0)
            popsize = got.population.shape[0]
            n = min(popsize, K + 1)
            np.testing.assert_allclose(
                got.population[:n], points[order][:n], err_msg=path
            )
            np.testing.assert_allclose(got.fitness[:n], losses[order][:n])
            # Copies of x fill the rest, as an empty archive does for all.
            empty = write(_bundle(k=0), state, jr.key(5), S0)
            np.testing.assert_allclose(
                got.population[n:], empty.population[n:]
            )
            np.testing.assert_allclose(
                empty.population, jnp.broadcast_to(bundle.x, (popsize, DIM))
            )
            np.testing.assert_allclose(empty.fitness, float(bundle.f))
            np.testing.assert_allclose(got.std, empty.std)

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
