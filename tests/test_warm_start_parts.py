"""The optimizer half of the warm-start variants (ADR 0015).

l2co ADR 0030 names five ways to start L-BFGS after a switch. Three of
them need something from this package, and each has a class here:

* the outgoing distribution's ``mean`` and its normalized diagonal shape
  ``diag_scale`` in :class:`TransferBundle`, read by a warm-start reader;
* a first-step scale in the L-BFGS state (``sigma_step``, ``diag_step``);
* a per-member L-BFGS for ``popsize`` ``m > 1`` (``top_m``).
"""

#                                                                       Modules
# =============================================================================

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
    OptimizationStep,
    TransferBundle,
    build_warm_start_reader,
    optimizer_mapping,
    optimizer_parts,
    read_warm_start_absent,
    step_fevals,
    write_first_step,
)
from l2co_optimizers._src.core.state_transfer import (
    CONF_ABSENT,
    CONF_EXACT,
    FAMILY_DISTRIBUTION,
)
from l2co_optimizers._src.lbfgs import (
    DEFAULT_MAX_LINESEARCH_STEPS,
    per_member,
    scale_by_first_step,
    stock_lbfgs,
)

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

DIM = 4

# An ill-conditioned bowl, so a shaped step differs from a plain one.
WEIGHTS = jnp.array([1.0, 4.0, 9.0, 16.0])


def _bowl(model):
    return jnp.sum(WEIGHTS * model**2)


def _noisy_bowl(model, key):
    return _bowl(model) * jnp.exp(0.1 * jr.normal(key, ()))


def _parts(name: str, model=None, **hyperparameters):
    return optimizer_parts(
        OptimizationStep(name, hyperparameters=hyperparameters),
        model=jnp.zeros(DIM) if model is None else model,
        loss_fn=_bowl,
        pass_rng=False,
    )


def _rms(x):
    return float(jnp.sqrt(jnp.mean(jnp.square(x))))


# =============================================================================
#                                                       The bundle's new fields


class TestBundleFields:
    def test_default_mean_is_nan_and_diag_scale_is_ones(self):
        x = {"a": jnp.zeros(2), "b": jnp.zeros((1, 3))}
        bundle = TransferBundle.absent(x, 1.0)
        assert jax.tree.structure(bundle.mean) == jax.tree.structure(x)
        assert jax.tree.structure(bundle.diag_scale) == jax.tree.structure(x)
        for leaf, ref in zip(
            jax.tree.leaves(bundle.mean), jax.tree.leaves(x), strict=True
        ):
            assert leaf.shape == ref.shape
            assert jnp.all(jnp.isnan(leaf))
        for leaf in jax.tree.leaves(bundle.diag_scale):
            assert jnp.all(leaf == 1.0)

    def test_explicit_values_are_kept(self):
        x = jnp.zeros(3)
        bundle = TransferBundle(
            x=x,
            f=jnp.asarray(0.0),
            sigma=jnp.asarray(1.0),
            conf_sigma=jnp.asarray(CONF_EXACT),
            mean=jnp.arange(3.0),
            diag_scale=jnp.full(3, 2.0),
        )
        assert jnp.array_equal(bundle.mean, jnp.arange(3.0))
        assert jnp.array_equal(bundle.diag_scale, jnp.full(3, 2.0))

    def test_old_and_new_bundles_agree_on_layout_under_a_switch(self):
        """A caller that sets the fields and one that does not can share
        one ``lax.switch``: every branch must return the same layout."""
        x = jnp.zeros(3)

        def old(_):
            return TransferBundle.absent(x, 0.0)

        def new(_):
            return TransferBundle(
                x=x,
                f=jnp.asarray(0.0),
                sigma=jnp.asarray(0.0),
                conf_sigma=jnp.asarray(CONF_ABSENT),
                mean=jnp.ones(3),
                diag_scale=jnp.ones(3),
            )

        out = jax.jit(lambda i: jax.lax.switch(i, (old, new), None))(1)
        assert jnp.array_equal(out.mean, jnp.ones(3))


# =============================================================================
#                                                          Warm-start readers


def _state(name: str, **fields):
    parts = _parts(name)
    state = parts.init_fn(jnp.zeros(DIM), jr.key(0))
    state = state.replace(mean=jnp.array([1.0, -2.0, 3.0, 0.5]), **fields)
    return parts, state


class TestWarmStartReaders:
    def test_mean_is_the_state_mean(self):
        parts, state = _state("sepcmaes")
        mean, _ = parts.warm_start_read_fn(state, jnp.zeros(DIM))
        assert jnp.allclose(mean, jnp.array([1.0, -2.0, 3.0, 0.5]))

    def test_sep_cma_es_reads_sqrt_c(self):
        C = jnp.array([1.0, 4.0, 9.0, 16.0])
        parts, state = _state("sepcmaes", C=C, std=jnp.asarray(0.3))
        _, diag = parts.warm_start_read_fn(state, jnp.zeros(DIM))
        expected = jnp.sqrt(C) / _rms(jnp.sqrt(C))
        assert jnp.allclose(diag, expected, rtol=1e-6)
        assert _rms(diag) == pytest.approx(1.0, rel=1e-6)

    def test_cma_es_reads_sqrt_diag_c(self):
        C = jnp.array(
            [
                [4.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.25, 0.0],
                [0.0, 0.0, 0.0, 9.0],
            ]
        )
        parts, state = _state("cmaes", C=C)
        _, diag = parts.warm_start_read_fn(state, jnp.zeros(DIM))
        widths = jnp.sqrt(jnp.diagonal(C))
        assert jnp.allclose(diag, widths / _rms(widths), rtol=1e-6)

    def test_cr_fm_nes_reads_d_sqrt_one_plus_v_squared(self):
        D = jnp.array([1.0, 2.0, 0.5, 1.5])
        v = jnp.array([0.0, 1.0, 2.0, -1.0])
        parts, state = _state("crfmnes", D=D, v=v)
        _, diag = parts.warm_start_read_fn(state, jnp.zeros(DIM))
        widths = D * jnp.sqrt(1.0 + v**2)
        assert jnp.allclose(diag, widths / _rms(widths), rtol=1e-6)

    def test_snes_reads_its_per_coordinate_std(self):
        std = jnp.array([0.1, 0.2, 0.4, 0.8])
        parts, state = _state("snes", std=std)
        _, diag = parts.warm_start_read_fn(state, jnp.zeros(DIM))
        assert jnp.allclose(diag, std / _rms(std), rtol=1e-6)

    def test_an_unrecognised_shape_reads_ones(self):
        """MA-ES holds its shape in ``M``, which the reader does not
        interpret: ones, so ``diag_step`` equals ``sigma_step``."""
        parts, state = _state("maes")
        mean, diag = parts.warm_start_read_fn(state, jnp.zeros(DIM))
        assert jnp.all(jnp.isfinite(mean))
        assert jnp.array_equal(diag, jnp.ones(DIM))

    def test_a_non_finite_shape_reads_ones(self):
        C = jnp.array([1.0, jnp.nan, 1.0, 1.0])
        parts, state = _state("sepcmaes", C=C)
        _, diag = parts.warm_start_read_fn(state, jnp.zeros(DIM))
        assert jnp.array_equal(diag, jnp.ones(DIM))

    def test_a_pytree_solution_keeps_its_structure(self):
        model = {"a": jnp.zeros(2), "b": jnp.zeros(3)}
        parts = _parts("sepcmaes", model=model)
        state = parts.init_fn(model, jr.key(0))
        state = state.replace(mean=jnp.arange(5.0))
        mean, diag = parts.warm_start_read_fn(state, model)
        assert jnp.array_equal(mean["a"], jnp.array([0.0, 1.0]))
        assert jnp.array_equal(mean["b"], jnp.array([2.0, 3.0, 4.0]))
        assert diag["a"].shape == (2,)
        assert diag["b"].shape == (3,)

    @pytest.mark.parametrize(
        "name, hyperparameters",
        [
            ("adam", {"learning_rate": 0.1}),
            ("lbfgs", {}),
            ("differentialevolution", {}),
            ("mr15ga", {}),
        ],
    )
    def test_every_other_optimizer_reads_absent(self, name, hyperparameters):
        parts = _parts(name, **hyperparameters)
        assert parts.warm_start_read_fn is read_warm_start_absent
        update_class = optimizer_mapping(name)(
            model=jnp.zeros(DIM),
            loss_fn=_bowl,
            pass_rng=False,
            opt_hash=0,
            **hyperparameters,
        )
        assert update_class.warm_start_read_fn is read_warm_start_absent

    def test_both_construction_paths_read_the_same(self):
        parts, state = _state("sepcmaes", C=jnp.array([1.0, 4.0, 9.0, 16.0]))
        update_class = optimizer_mapping("sepcmaes")(
            model=jnp.zeros(DIM), loss_fn=_bowl, pass_rng=False, opt_hash=0
        )
        x = jnp.zeros(DIM)
        for a, b in zip(
            parts.warm_start_read_fn(state, x),
            update_class.warm_start_read_fn(state, x),
            strict=True,
        ):
            assert jnp.array_equal(a, b)

    def test_a_distribution_reader_needs_unravel(self):
        with pytest.raises(ValueError, match="unravel_fn"):
            build_warm_start_reader("sepcmaes", FAMILY_DISTRIBUTION)

    def test_reader_is_jittable(self):
        parts, state = _state("cmaes")
        mean, diag = jax.jit(parts.warm_start_read_fn)(state, jnp.zeros(DIM))
        assert mean.shape == diag.shape == (DIM,)


# =============================================================================
#                                                      L-BFGS first step


def _bundle(sigma, diag_scale=None, conf=CONF_EXACT, x=None):
    x = jnp.full(DIM, 1.0) if x is None else x
    return TransferBundle(
        x=x,
        f=_bowl(x),
        sigma=jnp.asarray(sigma),
        conf_sigma=jnp.asarray(conf),
        diag_scale=diag_scale,
    )


def _trial_points(transform, state, x):
    """Every point the line search evaluates in one L-BFGS update."""
    seen = []

    def value_fn(p):
        jax.debug.callback(lambda q: seen.append(np.asarray(q)), p)
        return _bowl(p)

    value, grad = jax.value_and_grad(_bowl)(x)
    updates, new_state = transform.update(
        grad, state, x, value=value, grad=grad, value_fn=value_fn
    )
    return seen, updates, new_state


class TestFirstStep:
    def test_default_is_optax_lbfgs(self):
        """The scale starts at zero, so the chain is ``optax.lbfgs``."""
        ours, ref = stock_lbfgs(), optax.lbfgs()
        x = jnp.full(DIM, 1.0)
        s_ours, s_ref = ours.init(x), ref.init(x)
        for _ in range(4):
            value, grad = jax.value_and_grad(_bowl)(x)
            u_ours, s_ours = ours.update(
                grad, s_ours, x, value=value, grad=grad, value_fn=_bowl
            )
            u_ref, s_ref = ref.update(
                grad, s_ref, x, value=value, grad=grad, value_fn=_bowl
            )
            assert jnp.array_equal(u_ours, u_ref)
            x = x + u_ours

    def test_sigma_step_first_trial_has_rms_sigma_along_minus_g(self):
        transform = stock_lbfgs()
        x = jnp.full(DIM, 1.0)
        state = write_first_step(_bundle(0.05), transform.init(x))
        seen, _, new_state = _trial_points(transform, state, x)
        first = seen[0] - np.asarray(x)
        assert _rms(first) == pytest.approx(0.05, rel=1e-5)
        g = jax.grad(_bowl)(x)
        assert jnp.allclose(first / _rms(first), -g / _rms(g), rtol=1e-5)
        cleared = optax.tree.get(new_state, "first_step_scale")
        assert jnp.array_equal(cleared, jnp.zeros(DIM))

    def test_diag_step_is_shaped_by_the_diagonal(self):
        transform = stock_lbfgs()
        x = jnp.full(DIM, 1.0)
        diag = jnp.array([4.0, 2.0, 1.0, 0.5])
        diag = diag / _rms(diag)
        state = write_first_step(
            _bundle(0.05, diag_scale=diag), transform.init(x), shaped=True
        )
        seen, _, _ = _trial_points(transform, state, x)
        first = seen[0] - np.asarray(x)
        assert _rms(first) == pytest.approx(0.05, rel=1e-5)
        dg = diag * jax.grad(_bowl)(x)
        assert jnp.allclose(first / _rms(first), -dg / _rms(dg), rtol=1e-5)

    def test_diag_step_with_ones_is_sigma_step(self):
        transform = stock_lbfgs()
        x = jnp.full(DIM, 1.0)
        plain = write_first_step(_bundle(0.05), transform.init(x))
        shaped = write_first_step(
            _bundle(0.05), transform.init(x), shaped=True
        )
        _, u_plain, _ = _trial_points(transform, plain, x)
        _, u_shaped, _ = _trial_points(transform, shaped, x)
        assert jnp.allclose(u_plain, u_shaped)

    def test_only_the_first_step_is_changed(self):
        """After the warm step, the run is plain L-BFGS from there."""
        transform = stock_lbfgs()
        x = jnp.full(DIM, 1.0)
        state = write_first_step(_bundle(0.05), transform.init(x))
        _, updates, state = _trial_points(transform, state, x)
        x = x + updates
        stage = optax.tree.get(state, "first_step_scale")
        assert jnp.array_equal(stage, jnp.zeros(DIM))
        value, grad = jax.value_and_grad(_bowl)(x)
        u_next, _ = transform.update(
            grad, state, x, value=value, grad=grad, value_fn=_bowl
        )
        # The same step a stage with zero scale gives from this state.
        passthrough, _ = scale_by_first_step().update(
            u_next, scale_by_first_step().init(x), x, grad=grad
        )
        assert jnp.array_equal(u_next, passthrough)

    @pytest.mark.parametrize(
        "sigma, conf",
        [(0.05, CONF_ABSENT), (jnp.nan, CONF_EXACT), (0.0, CONF_EXACT)],
    )
    def test_an_unusable_scale_changes_nothing(self, sigma, conf):
        transform = stock_lbfgs()
        x = jnp.full(DIM, 1.0)
        written = write_first_step(
            _bundle(sigma, conf=conf), transform.init(x)
        )
        _, u_written, _ = _trial_points(transform, written, x)
        _, u_plain, _ = _trial_points(transform, transform.init(x), x)
        assert jnp.array_equal(u_written, u_plain)

    def test_without_grad_the_direction_comes_from_the_update(self):
        """After a reset the direction is a multiple of the gradient, so
        a caller that passes no ``grad`` gets the same first step."""
        stage = scale_by_first_step()
        x = jnp.full(DIM, 1.0)
        g = jax.grad(_bowl)(x)
        state = stage.init(x)._replace(first_step_scale=jnp.full(DIM, 0.05))
        with_grad, _ = stage.update(-0.3 * g, state, x, grad=g)
        without, _ = stage.update(-0.3 * g, state, x)
        assert jnp.allclose(with_grad, without)

    def test_write_refuses_a_state_without_the_stage(self):
        with pytest.raises(ValueError, match="first_step_scale"):
            write_first_step(_bundle(0.05), optax.adam(0.1).init(jnp.ones(3)))

    def test_parts_and_registry_states_take_the_write(self):
        parts = _parts("lbfgs")
        state = write_first_step(
            _bundle(0.05), parts.transform.init(jnp.ones(DIM))
        )
        assert _rms(optax.tree.get(state, "first_step_scale")) == (
            pytest.approx(0.05)
        )
        update_class = optimizer_mapping("lbfgs")(
            model=jnp.zeros(DIM),
            loss_fn=_noisy_bowl,
            pass_rng=True,
            opt_hash=0,
        )
        state = update_class.init_fn(jnp.ones((1, DIM)), jr.key(0))
        state = write_first_step(_bundle(0.05), state)
        assert _rms(optax.tree.get(state, "first_step_scale")) == (
            pytest.approx(0.05)
        )


# =============================================================================
#                                                         Per-member L-BFGS


STARTS = jnp.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [-2.0, 0.5, 0.0, 1.0],
        [0.3, -0.7, 2.0, -1.0],
    ]
)


def _registry(popsize, pass_rng=False):
    return optimizer_mapping("lbfgs")(
        model=jnp.zeros(DIM),
        loss_fn=_noisy_bowl if pass_rng else _bowl,
        pass_rng=pass_rng,
        opt_hash=0,
        popsize=popsize,
    )


def _run(update_class, params, n_steps):
    state = update_class.init_fn(params, jr.key(0))
    carry = (params, state, jr.key(1))
    step = eqx.filter_jit(update_class.step_fn)
    losses, fevals = [], []
    for _ in range(n_steps):
        carry, history = step(carry, {})
        losses.append(history.loss)
        fevals.append(int(history.fevals))
    return carry, jnp.stack(losses), fevals


class TestPerMember:
    def test_each_member_runs_as_its_own_lbfgs(self):
        m = STARTS.shape[0]
        update_class = _registry(m)
        assert update_class.popsize == m
        assert update_class.max_fevals_per_step == m * (
            DEFAULT_MAX_LINESEARCH_STEPS + 1
        )
        (params, _, _), losses, fevals = _run(update_class, STARTS, 6)
        assert losses.shape == (6, m)

        single_fevals = np.zeros(6, dtype=int)
        for i in range(m):
            (p_i, _, _), l_i, f_i = _run(_registry(1), STARTS[i : i + 1], 6)
            assert jnp.allclose(params[i], p_i[0], rtol=1e-5, atol=1e-6)
            assert jnp.allclose(losses[:, i], l_i[:, 0], rtol=1e-5, atol=1e-6)
            single_fevals += np.asarray(f_i)
        assert fevals == single_fevals.tolist()

    def test_members_do_not_share_state(self):
        """A member started at the optimum stays there; a shared state
        would move it with the others' curvature."""
        starts = STARTS.at[0].set(0.0)
        (params, _, _), _, _ = _run(_registry(3), starts, 4)
        assert jnp.allclose(params[0], 0.0)

    def test_stochastic_members_get_their_own_keys(self):
        starts = jnp.tile(STARTS[:1], (3, 1))
        (params, _, _), losses, fevals = _run(
            _registry(3, pass_rng=True), starts, 3
        )
        assert jnp.all(jnp.isfinite(losses))
        # Same start, different noise: the members part ways.
        assert not jnp.allclose(params[0], params[1])
        assert all(f >= 3 for f in fevals)

    def test_parts_path_is_per_member(self):
        m = STARTS.shape[0]
        parts = _parts("lbfgs", popsize=m)
        assert parts.popsize == m
        assert parts.max_fevals_per_step == m * (
            DEFAULT_MAX_LINESEARCH_STEPS + 1
        )
        single = _parts("lbfgs")
        assert single.popsize == 1

        state = parts.transform.init(STARTS)
        values, grads = jax.vmap(jax.value_and_grad(_bowl))(STARTS)
        updates, new_state = parts.transform.update(
            grads, state, STARTS, value=values, grad=grads, value_fn=_bowl
        )
        total = 0
        for i in range(m):
            s_i = single.transform.init(STARTS[i])
            u_i, n_i = single.transform.update(
                grads[i],
                s_i,
                STARTS[i],
                value=values[i],
                grad=grads[i],
                value_fn=_bowl,
            )
            assert jnp.allclose(updates[i], u_i, rtol=1e-5, atol=1e-7)
            total += int(step_fevals(s_i, n_i))
        assert int(step_fevals(state, new_state)) == total

    def test_per_member_takes_the_first_step_write(self):
        transform = per_member(stock_lbfgs())
        state = write_first_step(_bundle(0.05), transform.init(STARTS))
        scale = optax.tree.get(state, "first_step_scale")
        assert scale.shape == STARTS.shape
        assert jnp.allclose(scale, 0.05)
