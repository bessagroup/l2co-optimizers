"""The slope test of ADR 0012: does a width per coordinate follow curvature?

On a quadratic with known curvature ``h`` per coordinate, a shape is
proportional to ``1 / h``. So log(reading) against log(h) must have a slope
of -1, where the reading is the squared width. PGPE and DES reach it. Rprop
does not, so it has no shape reader.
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
from l2co_optimizers import OptimizationStep, optimizer_parts

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

DIM = 10
CURVATURE = jnp.geomspace(1.0, 1e4, DIM)


def _hessian(kind):
    if kind == "separable":
        return jnp.diag(CURVATURE)
    axes = jnp.linalg.qr(jr.normal(jr.key(3), (DIM, DIM)))[0]
    return axes @ jnp.diag(CURVATURE) @ axes.T


def _slope(reading, curvature):
    """The least-squares slope of log(reading) on log(curvature)."""
    x = jnp.log(curvature) - jnp.mean(jnp.log(curvature))
    y = jnp.log(reading) - jnp.mean(jnp.log(reading))
    return x @ y / (x @ x)


def _es_slopes(name, hessian, updates, seeds=16):
    """The slope of the shape reader after ``updates``, per seed."""

    def loss(x, **_):
        return 0.5 * x @ hessian @ x

    parts = optimizer_parts(
        OptimizationStep(optimizer=name, hyperparameters={}),
        model=jnp.zeros(DIM),
        loss_fn=loss,
        pass_rng=False,
    )

    def run(key):
        k_x, k_init, key = jr.split(key, 3)
        x = jr.uniform(k_x, (DIM,), minval=-1.0, maxval=1.0)

        def step(state, key):
            k_ask, k_tell = jr.split(key)
            rows, state = parts.ask_fn(x, state, k_ask)
            losses = jax.vmap(loss)(rows)
            return parts.tell_fn(state, rows, losses, k_tell), None

        state = parts.init_fn(x, k_init)
        state, _ = jax.lax.scan(step, state, jr.split(key, updates))
        shape = parts.switch_ports.read_bundle_shape(state, x)
        slope = _slope(shape.diagonal**2, jnp.diagonal(hessian))
        return slope, shape.has_diagonal

    slopes, present = jax.jit(jax.vmap(run))(jr.split(jr.key(0), seeds))
    assert bool(jnp.all(present))
    return np.asarray(slopes)


def _rprop_steps(hessian, updates, seeds=200):
    """Rprop's step sizes after ``updates``, per start."""
    transform = optax.rprop(1e-3)

    def run(key):
        x = jr.uniform(key, (DIM,), minval=-1.0, maxval=1.0)

        def step(carry, _):
            x, state = carry
            update, state = transform.update(hessian @ x, state, x)
            return (x + update, state), None

        (_, state), _ = jax.lax.scan(
            step, (x, transform.init(x)), None, length=updates
        )
        return optax.tree.get(state, "step_sizes")

    return jax.jit(jax.vmap(run))(jr.split(jr.key(0), seeds))


@pytest.mark.parametrize("name", ["des", "pgpe"])
class TestWidths:
    def test_separable(self, name):
        """The median is -1.00 for DES and -0.96 for PGPE."""
        slopes = _es_slopes(name, _hessian("separable"), 300)
        assert abs(np.median(slopes) + 1.0) < 0.1

    def test_rotated(self, name):
        """Against the curvature along each coordinate; a wider spread."""
        slopes = _es_slopes(name, _hessian("rotated"), 300)
        assert -1.3 < np.median(slopes) < -0.7

    def test_early_shape_is_too_round_not_wrong(self, name):
        """When the evidence gate opens, the slope is between -1 and 0."""
        slopes = _es_slopes(name, _hessian("separable"), 10)
        assert -1.0 < np.median(slopes) < 0.0


class TestRprop:
    @pytest.mark.parametrize("updates", [20, 100, 300])
    def test_separable_steps_ignore_curvature(self, updates):
        """Only the gradient's signs count, and they do not depend on h."""
        steps = _rprop_steps(_hessian("separable"), updates)
        round_steps = _rprop_steps(jnp.eye(DIM), updates)
        np.testing.assert_array_equal(steps, round_steps)
        slopes = jax.vmap(lambda s: _slope(s**2, CURVATURE))(steps)
        assert abs(float(jnp.median(slopes))) < 0.1

    @pytest.mark.parametrize("updates", [20, 100, 300])
    def test_rotated_steps_do_not_follow_curvature(self, updates):
        """Few starts come near a slope of -1; the rest scatter."""
        hessian = _hessian("rotated")
        steps = _rprop_steps(hessian, updates)
        slopes = jax.vmap(lambda s: _slope(s**2, jnp.diagonal(hessian)))(steps)
        near = jnp.mean((jnp.abs(slopes + 1.0) < 0.25).astype(float))
        assert float(near) < 0.25

    def test_no_reader(self):
        parts = optimizer_parts(
            OptimizationStep(
                optimizer="rprop", hyperparameters={"learning_rate": 1e-3}
            ),
            model=jnp.zeros(DIM),
            loss_fn=lambda x, **_: jnp.sum(x**2),
            pass_rng=False,
        )
        assert parts.switch_ports.read_shape is None


# =============================================================================
