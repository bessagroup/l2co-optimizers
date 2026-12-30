"""The shape in the ``warm`` transfer state (ADR 0018).

A shape says which directions of a search are wide and which are narrow.
These tests pin the slot and its checks, the evidence gate of the readers,
the reader for L-BFGS's step pairs, and one writer per receiver: a known
shape comes back, the width stays sigma, and an absent shape changes
nothing.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

import dataclasses

# Third-party
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

# Local
from l2co_optimizers import (
    GradientParts,
    Shape,
    TransferBundle,
    read_shape_absent,
    sanitize_warm_bundle,
)
from l2co_optimizers._src.core.shape import (
    gate_shape,
    shape_matrix,
    shape_present,
)
from l2co_optimizers._src.optimistix_implementations import (
    read_inverse_hessian,
)
from l2co_optimizers._src.warm_transfer import (
    SHAPE_WRITERS,
    warm_inverse_hessian,
)

from .test_warm_transfer import (
    DIM,
    S0,
    SWITCHABLE,
    _assert_equal,
    _assert_finite_where_it_was,
    _built,
    _bundle,
    _float_leaves,
    _no_gradients,
    _states,
)
from .toy_problems import sphere_problem

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

NAN = jnp.full(DIM, jnp.nan)
#: Receivers that hold a whole matrix, and those that hold a diagonal.
MATRIX = ("cmaes", "maes", "xnes", "iamalgamfull")
DIAGONAL = (
    "sepcmaes", "snes", "simplees", "pgpe", "des", "iamalgamunivariate",
)  # fmt: skip


@pytest.fixture(scope="module")
def problem():
    return sphere_problem(DIM)


def _shape(diagonal=True, widest=True, narrowest=True) -> Shape:
    """A known shape with the chosen parts, at determinant 1."""
    axes = jnp.linalg.qr(jr.normal(jr.key(7), (DIM, DIM)))[0]
    shape = Shape(
        scale=jnp.asarray(1.0),
        diagonal=jnp.geomspace(0.2, 5.0, DIM),
        directions=axes[:2],
        stretches=jnp.array([9.0, 0.1]),
        has_diagonal=jnp.asarray(True),
        has_direction=jnp.array([True, True]),
    )
    if not diagonal:
        shape = dataclasses.replace(shape, has_diagonal=jnp.asarray(False))
    return gate_shape(shape, jnp.asarray(True), jnp.array([widest, narrowest]))


def _unit(matrix):
    """The matrix at a mean diagonal of 1."""
    return matrix / jnp.mean(jnp.diagonal(matrix))


def _covariance(name, state):
    """The covariance the optimizer's ``_ask`` samples with."""
    eye = jnp.eye(DIM)
    if name == "crfmnes":
        core = eye + jnp.outer(state.v, state.v)
        return state.std**2 * state.D[:, None] * core * state.D
    if name == "cmaes":
        return state.std**2 * state.C
    if name == "sepcmaes":
        return state.std**2 * jnp.diag(state.C)
    if name == "maes":
        return state.std**2 * state.M @ state.M.T
    if name == "xnes":
        return state.std**2 * state.B.T @ state.B
    if name == "iamalgamfull":
        return state.C + state.std**2 * eye
    if name == "iamalgamunivariate":
        return jnp.diag((state.std + jnp.sqrt(state.C)) ** 2)
    return jnp.diag(jnp.broadcast_to(state.std, (DIM,)) ** 2)


def _width(covariance):
    return float(jnp.sqrt(jnp.mean(jnp.diagonal(covariance))))


#                                                       The slot and its checks
# =============================================================================


class TestSlot:
    def test_the_default_is_neutral(self):
        bundle = TransferBundle.absent(jnp.zeros(DIM), jnp.asarray(1.0))
        assert not bool(shape_present(bundle.shape))
        np.testing.assert_array_equal(bundle.shape.diagonal, jnp.ones(DIM))
        np.testing.assert_allclose(shape_matrix(bundle.shape), jnp.eye(DIM))

    def test_a_usable_shape_passes(self):
        got = sanitize_warm_bundle(_bundle(shape=_shape()), S0).shape
        for a, b in zip(
            jax.tree.leaves(got), jax.tree.leaves(_shape()), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("value", [jnp.nan, jnp.inf, 0.0, -1.0])
    def test_a_bad_diagonal_makes_the_whole_shape_absent(self, value):
        bad = dataclasses.replace(
            _shape(), diagonal=_shape().diagonal.at[1].set(value)
        )
        got = sanitize_warm_bundle(_bundle(shape=bad), S0).shape
        assert not bool(shape_present(got))
        np.testing.assert_allclose(shape_matrix(got), jnp.eye(DIM))

    @pytest.mark.parametrize("value", [jnp.nan, jnp.inf, 0.0, -1.0])
    def test_a_bad_stretch_drops_its_direction_only(self, value):
        bad = dataclasses.replace(
            _shape(), stretches=_shape().stretches.at[1].set(value)
        )
        got = sanitize_warm_bundle(_bundle(shape=bad), S0).shape
        assert bool(got.has_diagonal)
        np.testing.assert_array_equal(got.has_direction, [True, False])

    def test_a_non_finite_direction_is_dropped(self):
        bad = dataclasses.replace(
            _shape(), directions=_shape().directions.at[0, 2].set(jnp.nan)
        )
        got = sanitize_warm_bundle(_bundle(shape=bad), S0).shape
        np.testing.assert_array_equal(got.has_direction, [False, True])
        assert bool(jnp.all(jnp.isfinite(shape_matrix(got))))


#                                                                 The writers
# =============================================================================


class TestWriters:
    @pytest.mark.parametrize("name", MATRIX)
    def test_a_known_shape_comes_back(self, problem, name):
        for path, write, state in _states(problem, name):
            got = write(_bundle(shape=_shape()), state, jr.key(1), S0)
            cov = _covariance(name, got)
            np.testing.assert_allclose(
                _unit(cov),
                _unit(shape_matrix(_shape())),
                rtol=1e-3,
                atol=1e-3,
                err_msg=path,
            )
            np.testing.assert_allclose(_width(cov), 0.2, rtol=1e-4)

    @pytest.mark.parametrize("name", DIAGONAL)
    def test_a_known_diagonal_comes_back(self, problem, name):
        for path, write, state in _states(problem, name):
            got = write(_bundle(shape=_shape()), state, jr.key(1), S0)
            cov = _covariance(name, got)
            np.testing.assert_allclose(
                _unit(cov),
                _unit(jnp.diag(_shape().diagonal ** 2)),
                rtol=1e-3,
                err_msg=path,
            )
            np.testing.assert_allclose(_width(cov), 0.2, rtol=1e-4)

    def test_crfmnes_takes_the_diagonal_and_the_widest(self, problem):
        for _path, write, state in _states(problem, "crfmnes"):
            got = write(_bundle(shape=_shape()), state, jr.key(1), S0)
            cov = _covariance("crfmnes", got)
            wide = _shape(narrowest=False)
            np.testing.assert_allclose(
                _unit(cov), _unit(shape_matrix(wide)), rtol=1e-3, atol=1e-3
            )
            np.testing.assert_allclose(_width(cov), 0.2, rtol=1e-4)

    def test_crfmnes_keeps_its_own_v_without_a_widest(self, problem):
        for _path, write, state in _states(problem, "crfmnes"):
            shape = _shape(widest=False)
            got = write(_bundle(shape=shape), state, jr.key(1), S0)
            np.testing.assert_allclose(got.v, state.v)
            np.testing.assert_allclose(
                got.D / got.D[0],
                shape.diagonal / shape.diagonal[0],
                rtol=1e-5,
            )
            # Its ``tell`` rescales to determinant 1 without changing
            # ``std``, so anything else would jump in width.
            logs = jnp.sum(jnp.log(got.D))
            det = 2.0 * logs + jnp.log1p(jnp.sum(got.v**2))
            np.testing.assert_allclose(det, 0.0, atol=1e-4)

    @pytest.mark.parametrize("name", sorted(SHAPE_WRITERS))
    def test_without_a_sigma_the_width_is_its_own(self, problem, name):
        for _path, write, state in _states(problem, name):
            bundle = _bundle(shape=_shape(), sigma=jnp.asarray(0.0))
            got = write(bundle, state, jr.key(1), S0)
            np.testing.assert_allclose(
                _width(_covariance(name, got)),
                _width(_covariance(name, state)),
                rtol=1e-4,
            )

    @pytest.mark.parametrize("name", sorted(SHAPE_WRITERS))
    def test_the_written_state_samples_and_learns(self, problem, name):
        _, parts = _built(problem, name)
        for path, write, state in _states(problem, name):
            if path != "parts":
                continue
            state = write(_bundle(shape=_shape()), state, jr.key(1), S0)
            for i in range(3):
                rows, state = parts.ask_fn(
                    jnp.full(DIM, 0.3), state, jr.key(i)
                )
                losses = jnp.sum((rows - 0.5) ** 2, axis=1)
                assert bool(jnp.all(jnp.isfinite(rows))), name
                state = parts.tell_fn(state, rows, losses, jr.key(9 + i))

    def test_a_returning_receiver_takes_the_senders_shape(self, problem):
        for _path, write, state in _states(problem, "sepcmaes"):
            own = state.replace(C=jnp.geomspace(9.0, 1.0, DIM))
            kept = write(_bundle(), own, jr.key(1), S0)
            np.testing.assert_allclose(kept.C, own.C)
            taken = write(_bundle(shape=_shape()), own, jr.key(1), S0)
            assert float(taken.C[0]) < float(taken.C[-1])

    @pytest.mark.parametrize("name", ["iamalgamfull", "iamalgamunivariate"])
    def test_iamalgam_also_takes_the_incumbent(self, problem, name):
        """The shape write keeps the move of its best point to ``x``."""
        for _path, write, state in _states(problem, name):
            bundle = _bundle(shape=_shape())
            got = write(bundle, state, jr.key(1), S0)
            np.testing.assert_allclose(got.best_solution_shaped, bundle.x)
            np.testing.assert_allclose(got.best_fitness_shaped, bundle.f)

    def test_rprop_takes_the_ratios(self, problem):
        for _path, write, state in _states(problem, "rprop"):
            got = write(_bundle(shape=_shape()), state, jr.key(1), S0)
            steps = jnp.ravel(optax.tree.get(got, "step_sizes"))
            np.testing.assert_allclose(
                steps / steps[0],
                _shape().diagonal / _shape().diagonal[0],
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                float(jnp.sqrt(jnp.mean(steps**2))), 0.2, rtol=1e-4
            )
            previous = jnp.ravel(optax.tree.get(got, "prev_updates"))
            np.testing.assert_allclose(jnp.abs(previous), steps, rtol=1e-6)

    @pytest.mark.parametrize("name", ["bfgs", "dfp"])
    def test_a_solver_starts_from_the_shape(self, problem, name):
        bundle = _no_gradients(
            shape=_shape(), last_step=NAN, last_grad_change=NAN
        )
        for path, write, state in _states(problem, name):
            if path != "update_class":
                continue
            got = write(bundle, state, jr.key(1), S0)
            np.testing.assert_allclose(
                _unit(read_inverse_hessian(got)),
                _unit(shape_matrix(_shape())),
                rtol=1e-3,
                atol=1e-3,
            )

    @pytest.mark.parametrize("update", ["bfgs", "dfp"])
    def test_the_pairs_are_applied_on_top_of_the_shape(self, update):
        clean = sanitize_warm_bundle(_no_gradients(shape=_shape()), S0)
        H, _ = warm_inverse_hessian(clean, update)
        np.testing.assert_allclose(
            H @ clean.last_grad_change, clean.last_step, rtol=1e-3
        )

    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_nothing_changes_without_a_usable_shape(self, problem, name):
        """Absent, unusable, or no jump: the write is as it was."""
        bad = dataclasses.replace(_shape(), diagonal=NAN)
        resumed = {"moves_iterate": jnp.asarray(False)}
        for path, write, state in _states(problem, name):
            plain = write(_bundle(), state, jr.key(1), S0)
            got = write(_bundle(shape=bad), state, jr.key(1), S0)
            _assert_equal(got, plain, f"{name} ({path})")
            _assert_equal(
                write(
                    _bundle(shape=_shape(), **resumed), state, jr.key(1), S0
                ),
                write(_bundle(**resumed), state, jr.key(1), S0),
                f"{name} ({path})",
            )
            shaped = write(_bundle(shape=_shape()), state, jr.key(1), S0)
            _assert_finite_where_it_was(state, shaped, f"{name} ({path})")
            taken = name in SHAPE_WRITERS or name in ("bfgs", "dfp", "rprop")
            same = all(
                np.array_equal(a, b, equal_nan=True)
                for a, b in zip(
                    _float_leaves(shaped), _float_leaves(plain), strict=True
                )
            )
            assert same != taken, f"{name} ({path})"


#                                                                 The readers
# =============================================================================


def _lbfgs(A, x0, steps):
    """L-BFGS after ``steps`` steps on ``x' A x / 2``: state and point."""

    def loss(x, **_):
        return 0.5 * x @ A @ x

    _, parts = _built(
        {"model": jnp.zeros(len(x0)), "loss_fn": loss, "pass_rng": False},
        "lbfgs",
    )
    assert isinstance(parts, GradientParts)
    x, state = x0, parts.transform.init(x0)
    for _ in range(steps):
        f, g = jax.value_and_grad(loss)(x)
        update, state = parts.transform.update(
            g, state, x, value=f, grad=g, value_fn=loss
        )
        x = x + update
    return parts, state, x


class TestReaders:
    @pytest.mark.parametrize("name", SWITCHABLE)
    def test_every_entry_reads_the_same_layout(self, problem, name):
        _, parts = _built(problem, name)
        x = jnp.full(DIM, 0.1)
        absent = read_shape_absent(None, x)
        for path, _write, state in _states(problem, name):
            if path != "parts":
                continue
            got = parts.switch_ports.read_bundle_shape(state, x)
            # Nothing is learned before the first step.
            assert not bool(shape_present(got)), name
            for a, b in zip(
                jax.tree.leaves(got), jax.tree.leaves(absent), strict=True
            ):
                assert a.shape == b.shape and a.dtype == b.dtype, name

    def test_a_shape_counts_after_enough_updates(self, problem):
        _, parts = _built(problem, "sepcmaes")
        rate, _ = parts.switch_ports.shape_rates
        enough = int(np.ceil(1.0 / rate))
        for path, _write, state in _states(problem, "sepcmaes"):
            if path != "parts":
                continue
            state = state.replace(C=jnp.geomspace(9.0, 1.0, DIM))
            for updates, learned in ((enough - 1, False), (enough, True)):
                got = parts.switch_ports.read_bundle_shape(
                    state.replace(generation_counter=updates), NAN
                )
                assert bool(got.has_diagonal) == learned

    @pytest.mark.parametrize("name", ["snes", "simplees", "pgpe", "des"])
    def test_widths_survive_a_round_trip(self, problem, name):
        """What one sends, a fresh copy of it takes back exactly."""
        _, parts = _built(problem, name)
        rate, _ = parts.switch_ports.shape_rates
        widths = 0.2 * jnp.geomspace(0.1, 10.0, DIM)
        for _path, write, state in _states(problem, name):
            sender = state.replace(
                std=widths, generation_counter=int(np.ceil(1.0 / rate))
            )
            shape = parts.switch_ports.read_bundle_shape(sender, NAN)
            got = write(_bundle(shape=shape), state, jr.key(1), S0)
            np.testing.assert_allclose(
                got.std / got.std[0], widths / widths[0], rtol=1e-4
            )

    def test_lbfgs_reads_a_separable_valley_exactly(self):
        A = jnp.diag(jnp.geomspace(1.0, 100.0, DIM))
        parts, state, x = _lbfgs(A, jnp.ones(DIM), 5)
        shape = parts.switch_ports.read_bundle_shape(state, x)
        assert bool(shape.has_diagonal)
        np.testing.assert_allclose(
            _unit(shape_matrix(shape)), _unit(jnp.linalg.inv(A)), atol=1e-2
        )

    def test_lbfgs_reads_nothing_from_too_few_pairs(self):
        A = jnp.diag(jnp.geomspace(1.0, 100.0, DIM))
        parts, state, x = _lbfgs(A, jnp.ones(DIM), 1)
        shape = parts.switch_ports.read_bundle_shape(state, x)
        assert not bool(shape_present(shape))

    def test_lbfgs_reads_directions_from_a_rotated_valley(self):
        axes = jnp.linalg.qr(jr.normal(jr.key(3), (DIM, DIM)))[0]
        A = axes @ jnp.diag(jnp.geomspace(1.0, 1e3, DIM)) @ axes.T
        parts, state, x = _lbfgs(A, jnp.ones(DIM), 9)
        shape = parts.switch_ports.read_bundle_shape(state, x)
        assert not bool(shape.has_diagonal)
        assert bool(jnp.any(shape.has_direction))
        # The steepest wall has the most curvature: the narrowest axis.
        assert abs(float(shape.directions[1] @ axes[:, -1])) > 0.95

    def test_a_switch_from_lbfgs_changes_crfmnes(self, problem):
        """L-BFGS hands its valley to CR-FM-NES (ADR 0018)."""
        A = jnp.diag(jnp.geomspace(1.0, 100.0, DIM))
        parts, state, x = _lbfgs(A, jnp.ones(DIM), 5)
        shape = parts.switch_ports.read_bundle_shape(state, x)
        for _path, write, fresh in _states(problem, "crfmnes"):
            without = write(_bundle(), fresh, jr.key(1), S0)
            got = write(_bundle(shape=shape), fresh, jr.key(1), S0)
            np.testing.assert_allclose(without.D, fresh.D)
            np.testing.assert_allclose(
                got.D / got.D[0], jnp.geomspace(1.0, 0.1, DIM), rtol=0.05
            )


# =============================================================================
