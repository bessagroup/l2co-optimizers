"""Step pairs from a ``warm`` bundle's archive (ADR 0017)."""

#                                                                       Modules
# =============================================================================

# Third-party
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

# Local
from l2co_optimizers import TransferBundle
from l2co_optimizers._src.core.secant_pairs import (
    inverse_update,
    usable_pairs,
    warm_secant_pairs,
    with_newest_pair,
)
from l2co_optimizers._src.core.state_transfer import sanitize_warm_bundle

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

DIM = 4
#: A quadratic ``x' A x / 2`` whose minimum is zero.
A = jnp.diag(jnp.array([1.0, 2.0, 5.0, 10.0]))
NAN = jnp.full(DIM, jnp.nan)


def _loss(x):
    return 0.5 * x @ A @ x


def _bundle(points, gradients=True, **overrides):
    """A sanitized bundle whose archive holds ``points``, in that order."""
    points = jnp.asarray(points)
    losses = jax.vmap(_loss)(points)
    best = points[jnp.argmin(losses)]
    fields = {
        "x": best,
        "f": _loss(best),
        "sigma": jnp.asarray(0.2),
        "conf_sigma": jnp.asarray(1.0),
        "moves_iterate": jnp.asarray(True),
        "g_best": A @ best,
        "archive_x": points,
        "archive_f": losses,
        "archive_g": points @ A if gradients else jnp.full_like(points, NAN),
    }
    fields.update(overrides)
    return sanitize_warm_bundle(TransferBundle(**fields), 0.5)


@pytest.fixture
def points():
    """Six points, not in the order of their losses."""
    return jr.normal(jr.key(0), (6, DIM))


def _descending(points):
    return points[jnp.argsort(-jax.vmap(_loss)(points))]


#                                                                       Pairs
# =============================================================================


def test_pairs_are_neighbors_from_the_worst_loss_to_the_best(points):
    s, y, count = warm_secant_pairs(_bundle(points), 8)
    steps = jnp.diff(_descending(points), axis=0)
    assert int(count) == 5
    np.testing.assert_allclose(s[:5], steps, rtol=1e-6)
    np.testing.assert_allclose(y[:5], steps @ A, rtol=1e-4, atol=1e-6)
    assert not jnp.any(s[5:]) and not jnp.any(y[5:])


def test_pairs_are_neighbors_in_time_when_the_archive_has_an_order(points):
    # ``points`` in the order of their evaluation; the archive holds them
    # best first, as a run hands them over.
    by_loss = jnp.argsort(jax.vmap(_loss)(points))
    assert not np.array_equal(by_loss, jnp.arange(6)[::-1])
    bundle = _bundle(points[by_loss], archive_order=by_loss.astype(float))
    s, y, count = warm_secant_pairs(bundle, 8)
    steps = jnp.diff(points, axis=0)
    assert int(count) == 5
    np.testing.assert_allclose(s[:5], steps, rtol=1e-6)
    np.testing.assert_allclose(y[:5], steps @ A, rtol=1e-4, atol=1e-6)
    # The rows of the archive keep their order.
    np.testing.assert_array_equal(bundle.archive_x, points[by_loss])


def test_one_row_without_a_time_gives_the_order_by_loss(points):
    order = jnp.arange(6.0).at[3].set(jnp.inf)
    bundle = _bundle(points, archive_order=order)
    assert bool(jnp.isnan(bundle.archive_order[3]))
    want = warm_secant_pairs(_bundle(points), 8)
    for a, b in zip(warm_secant_pairs(bundle, 8), want, strict=True):
        np.testing.assert_array_equal(a, b)
    # A row without a gradient gives no pair, so its time does not count.
    grads = bundle.archive_g.at[3].set(jnp.nan)
    bundle = _bundle(points, archive_order=order, archive_g=grads)
    s, _, count = warm_secant_pairs(bundle, 8)
    assert int(count) == 4
    np.testing.assert_allclose(s[2], points[4] - points[2], rtol=1e-6)


def test_a_rejected_row_loses_its_time(points):
    losses = jax.vmap(_loss)(points).at[2].set(jnp.nan)
    bundle = _bundle(points, archive_f=losses, archive_order=jnp.arange(6.0))
    assert bool(jnp.isnan(bundle.archive_order[2]))
    assert int(warm_secant_pairs(bundle, 8).count) == 4


def test_the_newest_pairs_stay_when_there_are_too_many(points):
    s, _, count = warm_secant_pairs(_bundle(points), 2)
    assert int(count) == 2
    np.testing.assert_allclose(
        s, jnp.diff(_descending(points), axis=0)[-2:], rtol=1e-6
    )


def test_the_own_pair_is_the_newest(points):
    step = jnp.full(DIM, 0.01)
    bundle = _bundle(points, last_step=step, last_grad_change=A @ step)
    s, _, count = warm_secant_pairs(bundle, 8)
    assert int(count) == 6
    np.testing.assert_allclose(s[5], step)


def test_a_pair_that_is_there_twice_counts_once(points):
    ordered = _descending(points)
    step = ordered[-1] - ordered[-2]
    change = ordered[-1] @ A - ordered[-2] @ A
    for sign in (1.0, -1.0):
        bundle = _bundle(
            ordered, last_step=sign * step, last_grad_change=sign * change
        )
        assert int(warm_secant_pairs(bundle, 8).count) == 5


def test_negative_curvature_gives_no_pair(points):
    bundle = _bundle(points)
    wrong = _bundle(points, archive_g=-bundle.archive_g)
    assert int(warm_secant_pairs(wrong, 8).count) == 0


def test_a_step_as_short_as_a_rounding_error_gives_no_pair():
    x = jnp.ones(DIM)
    s = jnp.stack([jnp.full(DIM, 1e-10), jnp.full(DIM, 1e-3), 0.0 * x])
    np.testing.assert_array_equal(
        usable_pairs(s, s @ A, x), [False, True, False]
    )


@pytest.mark.parametrize("order", [None, jnp.arange(6.0)])
def test_rows_of_a_population_optimizer_give_only_the_own_pair(points, order):
    step = jnp.full(DIM, 0.01)
    bundle = _bundle(
        points,
        gradients=False,
        last_step=step,
        last_grad_change=A @ step,
        archive_order=order,
    )
    s, y, count = warm_secant_pairs(bundle, 8)
    assert int(count) == 1
    np.testing.assert_allclose(s[0], step)
    np.testing.assert_allclose(y[0], A @ step)
    empty = warm_secant_pairs(_bundle(points, gradients=False), 8)
    assert int(empty.count) == 0


def test_a_row_without_a_gradient_is_skipped(points):
    ordered = _descending(points)
    bundle = _bundle(ordered)
    grads = bundle.archive_g.at[2].set(jnp.nan)
    s, _, count = warm_secant_pairs(_bundle(ordered, archive_g=grads), 8)
    assert int(count) == 4
    np.testing.assert_allclose(s[1], ordered[3] - ordered[1], rtol=1e-6)


@pytest.mark.parametrize("rows", [0, 1])
def test_a_short_archive_gives_no_pair(points, rows):
    bundle = _bundle(points)
    bundle = _bundle(
        points,
        archive_x=points[:rows],
        archive_f=bundle.archive_f[:rows],
        archive_g=bundle.archive_g[:rows],
    )
    s, y, count = warm_secant_pairs(bundle, 3)
    assert s.shape == y.shape == (3, DIM) and int(count) == 0


def test_the_newest_pair_fills_an_absent_own_pair_only(points):
    filled = with_newest_pair(_bundle(points))
    ordered = _descending(points)
    np.testing.assert_allclose(
        filled.last_step, ordered[-1] - ordered[-2], rtol=1e-6
    )
    step = jnp.full(DIM, 0.01)
    kept = with_newest_pair(
        _bundle(points, last_step=step, last_grad_change=A @ step)
    )
    np.testing.assert_allclose(kept.last_step, step)
    absent = with_newest_pair(_bundle(points, gradients=False))
    assert bool(jnp.all(jnp.isnan(absent.last_step)))


def test_the_inverse_update_satisfies_the_secant_equation():
    s = jnp.array([1.0, -2.0, 0.5, 0.0])
    H = inverse_update(jnp.eye(DIM), s, A @ s)
    np.testing.assert_allclose(H @ (A @ s), s, atol=1e-5)


# =============================================================================
