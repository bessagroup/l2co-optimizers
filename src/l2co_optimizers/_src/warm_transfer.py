"""The writers of the ``warm`` transfer state (ADR 0016).

``full``, the handshake every switch used before, hands the incoming
optimizer a point and a scale. ``warm`` also hands it what the run saw:
the gradient at the point handed over, good points it evaluated (an
archive) and the last secant pair. Each optimizer gets one ``warm``
writer, built here at construction time like its ``full`` writer:

``warm_write_fn(bundle, opt_state, key, s0) -> opt_state``

Every ``warm`` writer first sanitizes the bundle
(:func:`~l2co_optimizers._src.core.state_transfer.sanitize_warm_bundle`):
the per-slot degeneracy checks and the sigma clamp around the
receiver's init scale ``s0``. It then runs the receiver's ``full``
writer on the sanitized bundle, and, where this module has one, a
class-specific writer that uses the new slots:

* DE, SHADE, PSO: the population from the archive, the gap filled
  around ``x`` at sigma (:func:`warm_population`).
* TuRBO, RBF trust region: the archive as model data, the centre at
  ``x`` and the trust region's size from sigma.
* the Adam family and RMSprop: moments from ``g_best`` and sigma; Rprop:
  its first step's sign from ``g_best``.
* the mutation GAs (MR15, SAMR, GESMR): the parents from the archive,
  each with its own loss (ADR 0017).
* the quasi-Newton receivers (``bfgs``, ``dfp``, ``lbfgs``, ``ipopt``,
  ``trustconstr``): step pairs from the archive's gradients and the
  secant pair (ADR 0017), the size of the first inverse Hessian and the
  first step.
* ``bfgs``, ``dfp`` and ``nonlinearcg``: the first length their line
  search tries, from sigma (ADR 0017). ``nonlinearcg`` also gets its
  previous direction from the secant pair.

* the evolution strategies in :data:`SHAPE_WRITERS`, ``bfgs``, ``dfp``
  and Rprop: the sender's shape (ADR 0018).
* every optimizer that samples around a mean: the sender's mean, if it
  has one, instead of ``x`` (ADR 0016).

A gradient receiver without one of these resets its momentum and
previous-gradient fields when the iterate moves. Every writer gates the
work that a jump justifies on ``bundle.moves_iterate``, which the
sanitizer clears when the bundle has no usable location.

The writers read optimizer states by their field names, as the ``full``
writers do, and import no optimizer module at import time: the
factories of those modules import this one.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

from collections.abc import Callable

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, PRNGKeyArray, PyTree

# Local
from l2co_optimizers._src.core.secant_pairs import (
    inverse_update,
    warm_secant_pairs,
    with_newest_pair,
)
from l2co_optimizers._src.core.shape import (
    Shape,
    shape_matrix,
    shape_present,
)
from l2co_optimizers._src.core.state_transfer import (
    ADAM_STYLE,
    FAMILY_GRADIENT,
    TransferBundle,
    _flat,
    _rms,
    build_transfer_fns,
    flat_rows,
    make_write_gradient,
    sanitize_warm_bundle,
    transfer_spec_for,
    warm_archive_rows,
    warm_gradient_present,
    warm_inverse_curvature,
    warm_location_valid,
    warm_mean_present,
    warm_pair_present,
    warm_sigma_present,
)
from l2co_optimizers._src.core.typing import WarmWriteFunction
from l2co_optimizers._src.core.utils import normalize_key

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

__all__ = [
    "WARM_WRITERS",
    "build_warm_write_fn",
    "warm_population",
]

#: Field names that hold a momentum, zeroed when the iterate moves.
_MOMENTUM_FIELDS = ("mu", "m", "trace")

#: Field names that hold the previous gradient or update.
_PREVIOUS_FIELDS = ("prev_updates", "previous_gradient")

#: The Adam family: bias-corrected first and second moments.
ADAM_FAMILY: tuple[str, ...] = (*ADAM_STYLE, "adamax", "adamaxw")


#                                                        Optax state helpers
# =============================================================================


def _map_fields(
    state: PyTree,
    fns: dict[str, Callable],
    within: tuple[str, ...] = (),
) -> PyTree:
    """Apply ``fns[name]`` to every field called ``name`` in an optax state.

    optax states are named tuples nested in tuples (a chain) and, for a
    few wrappers, dicts. ``optax.tree.set`` writes one value to every
    match; this maps each match through its own function, so a chain
    with two Adam stages keeps two different moments. With ``within``,
    only a named tuple that has all of those fields is changed: Adam's
    ``count`` changes, a learning-rate schedule's ``count`` does not.
    """
    if isinstance(state, tuple) and hasattr(state, "_fields"):
        here = all(name in state._fields for name in within)
        changes = {}
        for name in state._fields:
            value = getattr(state, name)
            if here and name in fns and value is not None:
                changes[name] = fns[name](value)
            else:
                changes[name] = _map_fields(value, fns, within)
        return state._replace(**changes)
    if isinstance(state, (tuple, list)):
        return type(state)(_map_fields(part, fns, within) for part in state)
    if isinstance(state, dict):
        return {
            key: _map_fields(value, fns, within)
            for key, value in state.items()
        }
    return state


def _find_fields(state: PyTree, name: str) -> list:
    """Every value of a field called ``name`` in an optax state."""
    found = []

    def visit(node):
        if isinstance(node, tuple) and hasattr(node, "_fields"):
            for field in node._fields:
                value = getattr(node, field)
                if field == name and value is not None:
                    found.append(value)
                else:
                    visit(value)
        elif isinstance(node, (tuple, list)):
            for part in node:
                visit(part)
        elif isinstance(node, dict):
            for part in node.values():
                visit(part)

    visit(state)
    return found


def _find_stages(state: PyTree, fields: tuple[str, ...]) -> list:
    """Every named tuple in an optax state that has all of ``fields``."""
    found = []

    def visit(node):
        if isinstance(node, tuple) and hasattr(node, "_fields"):
            if all(name in node._fields for name in fields):
                found.append(node)
            for name in node._fields:
                visit(getattr(node, name))
        elif isinstance(node, (tuple, list)):
            for part in node:
                visit(part)
        elif isinstance(node, dict):
            for part in node.values():
                visit(part)

    visit(state)
    return found


def _like(source: PyTree, target: PyTree) -> PyTree:
    """``source`` broadcast leaf by leaf to ``target``'s shapes and dtypes.

    A gradient optimizer's moments mirror its parameters, which on the
    ``UpdateClass`` path carry a leading member axis of one; the bundle
    holds one solution.
    """
    return jax.tree.map(
        lambda t, s: jnp.broadcast_to(
            jnp.asarray(s, dtype=float), jnp.shape(t)
        ).astype(jnp.asarray(t).dtype),
        target,
        source,
    )


def _where(pred: Array, new: PyTree, old: PyTree) -> PyTree:
    """``new`` where the scalar ``pred`` holds, else ``old``, leaf-wise."""
    return jax.tree.map(
        lambda a, b: jnp.where(pred, a, b).astype(jnp.asarray(b).dtype),
        new,
        old,
    )


def _zero_moments(
    bundle: TransferBundle, opt_state: PyTree, momentum: bool = True
) -> PyTree:
    """Reset momentum and previous-gradient fields when the iterate moves.

    A momentum is zeroed. A previous gradient becomes ``g_best`` when the
    bundle has one, and zero otherwise: either way it no longer
    describes the neighbourhood the optimizer left (ADR 0016, l2co
    inventory finding Q19).
    """
    jumping = jnp.asarray(bundle.moves_iterate)
    g_ok = warm_gradient_present(bundle)

    def zero(value):
        return _where(jumping, jax.tree.map(jnp.zeros_like, value), value)

    def previous(value):
        seeded = _where(
            g_ok,
            _like(bundle.g_best, value),
            jax.tree.map(jnp.zeros_like, value),
        )
        return _where(jumping, seeded, value)

    fns: dict[str, Callable] = dict.fromkeys(_PREVIOUS_FIELDS, previous)
    if momentum:
        fns.update(dict.fromkeys(_MOMENTUM_FIELDS, zero))
    return _map_fields(opt_state, fns)


#                                                          Gradient writers
# =============================================================================


def _generic_gradient(full_write: Callable, name: str) -> Callable:
    """``full`` on the sanitized bundle, then reset what a jump stales."""
    # SM3's ``mu`` is its factored second moment, not a momentum: zeroing
    # it would make the next step divide by nothing.
    momentum = name != "sm3"
    previous_adan = name == "adan"

    def write(bundle, opt_state, key, s0):
        del key, s0
        opt_state = full_write(bundle, opt_state)
        opt_state = _zero_moments(bundle, opt_state, momentum=momentum)
        if previous_adan:
            # Adan keeps the previous gradient as ``g`` and a moment of
            # gradient differences as ``v``; both describe the old place.
            opt_state = _zero_moments_named(bundle, opt_state, ("g", "v"))
        return opt_state

    return write


def _zero_moments_named(
    bundle: TransferBundle, opt_state: PyTree, names: tuple[str, ...]
) -> PyTree:
    """Zero the fields ``names`` when the iterate moves."""
    jumping = jnp.asarray(bundle.moves_iterate)

    def zero(value):
        return _where(jumping, jax.tree.map(jnp.zeros_like, value), value)

    return _map_fields(opt_state, dict.fromkeys(names, zero))


def _seed_scale(bundle: TransferBundle, s0: Array) -> tuple[Array, Array]:
    """The scale a writer seeds with: sigma, else the init scale ``s0``."""
    s0 = jnp.asarray(s0, dtype=float)
    s0_ok = jnp.isfinite(s0) & (s0 > 0.0)
    sigma_ok = warm_sigma_present(bundle)
    scale = jnp.where(sigma_ok, bundle.sigma, jnp.where(s0_ok, s0, 1.0))
    return scale, sigma_ok | s0_ok


def _adam_writer(
    full_write: Callable,
    learning_rate: float,
    b1: float,
    b2: float,
    infinity_norm: bool,
) -> Callable:
    """Moments from ``g_best`` and sigma for the Adam family.

    The step is ``lr * m_hat / (sqrt(v_hat) + eps)``. With ``m_hat = g``
    and ``sqrt(v_hat) = lr * |g| / s`` every coordinate whose gradient is
    not zero steps ``s * sign(g)``, so the step has RMS ``s`` over those
    coordinates. The stored moments are the bias-corrected ones times
    ``1 - b**t`` at the stored count, raised to one when it is zero.
    AdaMax divides by ``v`` itself, uncorrected. AMSGrad's ``nu_max``
    holds the corrected maximum, so it gets ``v_hat``. When the iterate
    moves without a gradient, the moments and the count reset.
    """
    lr = abs(float(learning_rate))

    def write(bundle, opt_state, key, s0):
        del key
        opt_state = full_write(bundle, opt_state)
        opt_state = _zero_moments(bundle, opt_state)
        jumping = jnp.asarray(bundle.moves_iterate)
        scale, scale_ok = _seed_scale(bundle, s0)
        seed = jumping & warm_gradient_present(bundle) & scale_ok
        reset = jumping & ~seed

        counts = [
            stage.count
            for stage in _find_stages(opt_state, ("mu", "nu", "count"))
        ]
        t = (
            jnp.maximum(jnp.asarray(counts[0]), 1)
            if counts
            else jnp.asarray(1)
        )
        tf = jnp.asarray(t, dtype=float)
        root_v = lr * jnp.abs(_flat(bundle.g_best)) / scale

        def unflat(flat, value):
            _, unravel = ravel_pytree(bundle.g_best)
            return _like(unravel(flat), value)

        def first(value):
            new = _like(bundle.g_best, value)
            new = jax.tree.map(lambda a: a * (1.0 - b1**tf), new)
            return _seeded(new, value)

        def second(value):
            if infinity_norm:
                return _seeded(unflat(root_v, value), value)
            new = unflat(root_v**2 * (1.0 - b2**tf), value)
            return _seeded(new, value)

        def second_max(value):
            return _seeded(unflat(root_v**2, value), value)

        def count(value):
            value = jnp.asarray(value)
            new = jnp.where(seed, t, jnp.where(reset, 0, value))
            return new.astype(value.dtype)

        def _seeded(new, value):
            zeros = jax.tree.map(jnp.zeros_like, value)
            return _where(seed, new, _where(reset, zeros, value))

        opt_state = _map_fields(
            opt_state,
            {"mu": first, "nu": second, "nu_max": second_max},
            within=("mu", "nu"),
        )
        return _map_fields(opt_state, {"count": count}, within=("mu", "nu"))

    return write


def _rmsprop_writer(full_write: Callable, learning_rate: float) -> Callable:
    """The second moment from ``g_best`` and sigma for RMSprop.

    RMSprop steps ``lr * g / sqrt(nu)``; ``sqrt(nu) = lr * |g| / s``
    makes that ``s * sign(g)``. When the iterate moves without a
    gradient, ``nu`` resets to zero, as at init.
    """
    lr = abs(float(learning_rate))

    def write(bundle, opt_state, key, s0):
        del key
        opt_state = full_write(bundle, opt_state)
        opt_state = _zero_moments(bundle, opt_state)
        jumping = jnp.asarray(bundle.moves_iterate)
        scale, scale_ok = _seed_scale(bundle, s0)
        seed = jumping & warm_gradient_present(bundle) & scale_ok
        reset = jumping & ~seed
        _, unravel = ravel_pytree(bundle.g_best)
        root_v = lr * jnp.abs(_flat(bundle.g_best)) / scale

        def second(value):
            new = _like(unravel(root_v**2), value)
            zeros = jax.tree.map(jnp.zeros_like, value)
            return _where(seed, new, _where(reset, zeros, value))

        return _map_fields(opt_state, {"nu": second})

    return write


def _rprop_writer(
    full_write: Callable, min_step_size: float, max_step_size: float
) -> Callable:
    """Rprop: step sizes from sigma, the first step's sign from ``g_best``.

    The ``full`` writer rescales ``step_sizes`` to RMS sigma and zeros
    ``prev_updates`` on a jump. Optax's Rprop emits ``prev_updates`` as
    its next step, so a zero buffer spends the first iteration standing
    still. With a gradient, ``prev_updates = step_sizes * sign(g)``
    makes that first iteration a descent step of the written size.

    When the shape has a diagonal, the step sizes take its ratios: a wide
    coordinate gets a long step. They stay at RMS sigma, up to the clip to
    Rprop's own bounds (ADR 0018).
    """

    def write(bundle, opt_state, key, s0):
        del key, s0
        opt_state = full_write(bundle, opt_state)
        steps = _find_fields(opt_state, "step_sizes")
        if not steps:
            return opt_state
        shape = bundle.shape
        widths = shape.diagonal / _rms(shape.diagonal)
        profiled = jnp.asarray(bundle.moves_iterate) & shape.has_diagonal

        def profile(value):
            _, unravel = ravel_pytree(bundle.x)
            size = jnp.where(
                warm_sigma_present(bundle), bundle.sigma, _rms(value)
            )
            new = jax.tree.map(
                lambda leaf: jnp.clip(leaf, min_step_size, max_step_size),
                _like(unravel(size * widths), value),
            )
            return _where(profiled, new, value)

        opt_state = _map_fields(opt_state, {"step_sizes": profile})
        steps = _find_fields(opt_state, "step_sizes")
        seed = jnp.asarray(bundle.moves_iterate) & warm_gradient_present(
            bundle
        )

        def previous(value):
            sign = jax.tree.map(jnp.sign, _like(bundle.g_best, value))
            new = jax.tree.map(lambda a, b: a * b, steps[0], sign)
            return _where(seed, new, value)

        return _map_fields(opt_state, {"prev_updates": previous})

    return write


#                                                     Quasi-Newton writers
# =============================================================================


def _first_step_length(bundle: TransferBundle) -> tuple[Array, Array]:
    """The RMS length of a receiver's first step: sigma, else ``h0 * |g|``."""
    sigma_ok = warm_sigma_present(bundle)
    h0, h_ok = warm_inverse_curvature(bundle)
    g_ok = warm_gradient_present(bundle)
    from_h0 = h0 * _rms(bundle.g_best)
    h_step_ok = h_ok & g_ok & jnp.isfinite(from_h0) & (from_h0 > 0.0)
    length = jnp.where(
        sigma_ok, bundle.sigma, jnp.where(h_step_ok, from_h0, 0.0)
    )
    return length, sigma_ok | h_step_ok


def _lbfgs_writer() -> Callable:
    """The curvature memory and the first step for optax's L-BFGS.

    The pairs are those of :func:`~l2co_optimizers._src.core.secant_pairs.
    warm_secant_pairs`: from the archive, with the bundle's own pair as the
    newest (ADR 0017). Optax's L-BFGS forms each pair on its next update,
    from the point and gradient it stored on the last one. With ``n``
    pairs, the older ``n - 1`` enter the memory in order, and ``x - s``
    and ``g_best - y`` of the newest are stored with ``count = n``. The
    first update after the switch, at ``x`` with gradient about
    ``g_best``, then stores about ``(s, y)`` in the next row and scales its
    preconditioner by ``s'y / y'y``. That needs ``g_best``.

    Without a usable pair the first step's length is set instead, through
    the ``scale_by_first_step`` stage (ADR 0015): sigma, else ``h0 *
    rms(g_best)``. On a jump the memory is cleared first, so no pair from
    another place survives. ``lbfgs`` with ``popsize`` m > 1 holds one
    state per member; each gets the same write.
    """

    def single(bundle: TransferBundle, opt_state: PyTree) -> PyTree:
        jumping = jnp.asarray(bundle.moves_iterate)
        weights = _find_fields(opt_state, "weights_memory")[0]
        rows = weights.shape[0]
        s, y, n = warm_secant_pairs(bundle, rows)
        use_pairs = jumping & warm_gradient_present(bundle) & (n > 0)
        newest = jnp.maximum(n - 1, 0)
        x_prev = _flat(bundle.x) - s[newest]
        g_prev = _flat(bundle.g_best) - y[newest]
        older = jnp.arange(rows) < newest
        inner = jnp.where(older, jnp.sum(s * y, axis=1), 1.0)
        _, unravel = ravel_pytree(bundle.x)

        def zero(value):
            return _where(jumping, jax.tree.map(jnp.zeros_like, value), value)

        def count(value):
            value = jnp.asarray(value)
            new = jnp.where(use_pairs, n, jnp.where(jumping, 0, value))
            return new.astype(value.dtype)

        def stored(flat):
            return lambda value: _where(
                use_pairs, _like(unravel(flat), value), zero(value)
            )

        def memory(pairs):
            tree = jax.vmap(unravel)(jnp.where(older[:, None], pairs, 0.0))

            def write_rows(value):
                new = jax.tree.map(
                    lambda new, old: jnp.reshape(new, jnp.shape(old)),
                    tree,
                    value,
                )
                return _where(use_pairs, new, zero(value))

            return write_rows

        def weight(value):
            new = jnp.where(older, 1.0 / inner, 0.0)
            return _where(use_pairs, new, zero(value))

        length, length_ok = _first_step_length(bundle)
        first = jumping & ~use_pairs & length_ok

        def first_step(value):
            new = jax.tree.map(lambda leaf: jnp.full_like(leaf, length), value)
            return _where(first, new, value)

        opt_state = _map_fields(
            opt_state,
            {
                "count": count,
                "params": stored(x_prev),
                "updates": stored(g_prev),
                "diff_params_memory": memory(s),
                "diff_updates_memory": memory(y),
                "weights_memory": weight,
            },
            within=("diff_params_memory",),
        )
        return _map_fields(opt_state, {"first_step_scale": first_step})

    def write(bundle, opt_state, key, s0):
        del key, s0
        if not _find_fields(opt_state, "diff_params_memory"):
            return opt_state
        counts = [
            stage.count
            for stage in _find_stages(opt_state, ("diff_params_memory",))
        ]
        if counts and jnp.ndim(counts[0]) == 1:
            # One state per member (ADR 0015): the same write for each.
            return jax.vmap(lambda st: single(bundle, st))(opt_state)
        return single(bundle, opt_state)

    return write


def _dfp_inverse(H: Array, s: Array, y: Array) -> Array:
    """The DFP update of an inverse Hessian ``H`` with the pair ``(s, y)``."""
    Hy = H @ y
    return (
        H
        - jnp.outer(Hy, Hy) / jnp.dot(y, Hy)
        + jnp.outer(s, s) / jnp.dot(s, y)
    )


def warm_inverse_hessian(
    bundle: TransferBundle, update: str = "bfgs"
) -> tuple[Array, Array]:
    """A quasi-Newton receiver's first inverse Hessian, from the bundle.

    ``h0 * M`` (:func:`~l2co_optimizers._src.core.state_transfer.
    warm_inverse_curvature`), then one update with each pair of
    :func:`~l2co_optimizers._src.core.secant_pairs.warm_secant_pairs`,
    oldest first (ADR 0017). An update that is not finite is skipped.
    ``M`` is the bundle's shape at a mean diagonal of 1, or the identity
    when there is none (ADR 0018).

    Parameters
    ----------
    bundle : TransferBundle
        A sanitized bundle.
    update : str
        ``"bfgs"`` or ``"dfp"``: the receiver's own inverse update.

    Returns
    -------
    tuple[Array, Array]
        ``(H, usable)``.
    """
    metric = _unit_matrix(bundle.shape)
    h0, h_ok = warm_inverse_curvature(with_newest_pair(bundle), metric)
    # Every neighboring pair of rows, and the bundle's own pair.
    limit = max(bundle.archive_f.shape[0], 1)
    s, y, count = warm_secant_pairs(bundle, limit)
    step = _dfp_inverse if update == "dfp" else inverse_update

    def one(H, pair):
        use, s_i, y_i = pair
        new = step(H, jnp.where(use, s_i, 1.0), jnp.where(use, y_i, 1.0))
        return jnp.where(use & jnp.all(jnp.isfinite(new)), new, H), None

    H, _ = jax.lax.scan(one, h0 * metric, (jnp.arange(limit) < count, s, y))
    return H, h_ok


def _write_first_length(
    solver_state: PyTree, length: Callable, use: Array
) -> PyTree:
    """Set the step length a backtracking search tries first.

    ``length`` maps the solver's own first length to the new one.

    Only a search that has not started, and whose state holds a
    ``step_size`` (:class:`~l2co_optimizers._src.optimistix_implementations.
    RecordingSearch`), takes it. The strong-Wolfe search of ``bfgs``
    computes its own first length and has no such field.
    """
    inner = getattr(solver_state.search_state, "inner", None)
    stored = getattr(inner, "step_size", None)
    if stored is None:
        return solver_state
    length = length(stored)
    use = use & solver_state.first_step & jnp.isfinite(length) & (length > 0)
    return eqx.tree_at(
        lambda s: s.search_state.inner.step_size,
        solver_state,
        jnp.where(use, length, stored).astype(stored.dtype),
    )


def _nonlinearcg_writer(full_write: Callable, method: str) -> Callable:
    """The previous direction and the first length for ``nonlinearcg``.

    Nonlinear conjugate gradients mixes its previous direction into the
    next one. The bundle holds the last step ``s``, which is that
    direction times a step length. An exact line search takes the length
    ``s'y / |g_prev|²``, with ``g_prev = g_best - y``, so the direction is
    ``s |g_prev|² / s'y``. With it, the default Polak-Ribiere rule gives
    the direction ``-g + (g'y / s'y) s``, whatever the true length was
    (ADR 0017). Without a pair the stored direction stays zero, and the
    first step is along ``-g``.

    The first step then has RMS length sigma: the line search starts at
    sigma over the size of that direction. It shortens the step when it
    fails, and later steps start from the solver's own first length.
    """
    from l2co_optimizers._src.optimistix_implementations import (
        NONLINEAR_CG_METHODS,
    )

    beta_rule = NONLINEAR_CG_METHODS[method]

    def write(bundle, opt_state, key, s0):
        del key, s0
        opt_state = full_write(bundle, opt_state)
        solver_state = getattr(opt_state, "solver_state", None)
        if solver_state is None:
            return opt_state
        fresh = jnp.asarray(bundle.moves_iterate) & solver_state.first_step
        gradient_ok = warm_gradient_present(bundle)
        g = jnp.where(gradient_ok, _flat(bundle.g_best), 0.0)

        pair_ok = fresh & gradient_ok & warm_pair_present(bundle)
        s = jnp.where(pair_ok, _flat(bundle.last_step), 0.0)
        y = jnp.where(pair_ok, _flat(bundle.last_grad_change), 0.0)
        g_prev = jnp.where(pair_ok, g - y, 0.0)
        curvature = jnp.where(pair_ok, jnp.dot(s, y), 1.0)
        previous = s * jnp.dot(g_prev, g_prev) / curvature
        pair_ok = pair_ok & jnp.all(jnp.isfinite(previous))
        previous = jnp.where(pair_ok, previous, 0.0)
        g_prev = jnp.where(pair_ok, g_prev, 0.0)

        def stored(flat, old):
            _, unravel = ravel_pytree(bundle.x)
            return _where(pair_ok, _like(unravel(flat), old), old)

        descent = solver_state.descent_state
        solver_state = eqx.tree_at(
            lambda st: (st.descent_state.y_diff, st.descent_state.grad),
            solver_state,
            (stored(previous, descent.y_diff), stored(g_prev, descent.grad)),
        )

        # The direction the solver takes first, as its own rule finds it.
        direction = beta_rule(g, g_prev, previous) * previous - g
        direction = jnp.where(jnp.dot(g, direction) < 0.0, direction, -g)
        rms = _rms(direction)
        use = (
            jnp.asarray(bundle.moves_iterate)
            & warm_sigma_present(bundle)
            & gradient_ok
            & (rms > 0.0)
        )
        length = bundle.sigma / jnp.where(use, rms, 1.0)
        return eqx.tree_at(
            lambda st: st.solver_state,
            opt_state,
            _write_first_length(solver_state, lambda own: length, use),
        )

    return write


def _optimistix_writer(update: str) -> Callable:
    """The first inverse Hessian and first length for ``bfgs`` and ``dfp``.

    The solver state keeps its estimate as an operator on the parameters
    (``f_info.hessian_inv``, or ``f_info.hessian`` when built to
    approximate the Hessian itself). On a jump with a usable ``h0`` it
    becomes :func:`warm_inverse_hessian` (its inverse for a Hessian
    estimate). The solver's own first step does not overwrite it: its
    pair is ``s = 0``, which the update skips. A Wolfe-search state that
    was seeded (:func:`~l2co_optimizers._src.optimistix_implementations.
    seed_inverse_hessian`) returns to the written matrix on a restart.

    The first step is ``-H g_best``. When it is longer than sigma, the
    backtracking search starts at the length that makes it sigma. It is
    never made longer than the solver's own first length, because one
    whole quasi-Newton step is the natural one (ADR 0017).

    Only a single-array parameter is written; a pytree parameter keeps
    the solver's own start.
    """

    def write(bundle, opt_state, key, s0):
        del key, s0
        solver_state = getattr(opt_state, "solver_state", None)
        f_info = getattr(solver_state, "f_info", None)
        y_leaves = jax.tree.leaves(getattr(opt_state, "y", None))
        if f_info is None or len(y_leaves) != 1:
            return opt_state
        inverse = hasattr(f_info, "hessian_inv")
        operator = (
            f_info.hessian_inv if inverse else getattr(f_info, "hessian", None)
        )
        matrix = getattr(operator, "pytree", None)
        if matrix is None or jnp.ndim(matrix) != 2:
            return opt_state
        H, ok = warm_inverse_hessian(bundle, update)
        new = H if inverse else jnp.linalg.inv(H)
        apply = (
            jnp.asarray(bundle.moves_iterate) & ok & jnp.all(jnp.isfinite(new))
        )
        new = jnp.where(apply, new, matrix).astype(matrix.dtype)
        f_info = eqx.tree_at(
            lambda f: f.hessian_inv.pytree if inverse else f.hessian.pytree,
            f_info,
            new,
        )
        seeded = solver_state.hessian_update_state
        if isinstance(seeded, jax.Array) and seeded.shape == new.shape:
            solver_state = eqx.tree_at(
                lambda s: (s.f_info, s.hessian_update_state),
                solver_state,
                (f_info, jnp.where(apply, new, seeded).astype(seeded.dtype)),
            )
        else:
            solver_state = eqx.tree_at(
                lambda s: s.f_info, solver_state, f_info
            )
        rms = _rms(H @ _flat(bundle.g_best))
        use = (
            apply
            & warm_sigma_present(bundle)
            & warm_gradient_present(bundle)
            & (rms > 0.0)
        )
        length = bundle.sigma / jnp.where(use, rms, 1.0)
        solver_state = _write_first_length(
            solver_state, lambda own: jnp.minimum(own, length), use
        )
        return eqx.tree_at(lambda s: s.solver_state, opt_state, solver_state)

    return write


def _module_writer(seed: Callable) -> Callable:
    """Wrap a port's own ``warm_seed(opt_state, bundle)``."""

    def write(bundle, opt_state, key, s0):
        del key, s0
        return seed(opt_state, bundle)

    return write


#                                                       Population writers
# =============================================================================


def _distinct_points(bundle: TransferBundle) -> tuple[Array, Array, Array]:
    """``x`` and the archive rows, and which of them to use.

    Returns ``(points, losses, valid)``. A rejected row, and a row bitwise
    equal to an earlier valid one, is not valid. Nothing is valid when
    the iterate does not move.
    """
    rows_ok = warm_archive_rows(bundle)
    archive = flat_rows(bundle.archive_x, rows_ok.shape[0])
    points = jnp.concatenate([_flat(bundle.x)[None], archive])
    losses = jnp.concatenate(
        [
            jnp.reshape(jnp.asarray(bundle.f, dtype=float), (1,)),
            bundle.archive_f,
        ]
    )
    valid = jnp.concatenate(
        [jnp.reshape(warm_location_valid(bundle), (1,)), rows_ok]
    )
    n = points.shape[0]
    same = jnp.all(points[:, None, :] == points[None, :, :], axis=-1)
    earlier = jnp.tril(jnp.ones((n, n), dtype=bool), k=-1)
    duplicate = jnp.any(same & earlier & valid[None, :], axis=1)
    valid = valid & ~duplicate & jnp.asarray(bundle.moves_iterate)
    return points, losses, valid


def _best_points(
    bundle: TransferBundle, popsize: int
) -> tuple[Array, Array, Array]:
    """``x`` and the best other points of the bundle, as ``popsize`` rows.

    The rows come best first (:func:`_x_then_best`).

    Returns ``(rows, losses, seeded)``. A row that is not seeded holds
    nothing useful.
    """
    points, losses, valid = _distinct_points(bundle)
    # Pad to at least ``popsize`` candidates so the slice is static.
    pad = max(popsize - points.shape[0], 0)
    points = jnp.concatenate(
        [points, jnp.full((pad, points.shape[1]), jnp.nan)]
    )
    losses = jnp.concatenate([losses, jnp.full((pad,), jnp.nan)])
    valid = jnp.concatenate([valid, jnp.zeros((pad,), dtype=bool)])
    take = _x_then_best(valid, losses, popsize)
    seeded = jnp.arange(popsize) < jnp.minimum(jnp.sum(valid), popsize)
    return points[take], losses[take], seeded


def _x_then_best(valid: Array, fitness: Array, count: int) -> Array:
    """Indices of ``count`` candidates: ``x`` and the best others.

    Candidate 0 is ``x``, the point the switch starts from. It is the
    run's last point, so more than ``count`` archive rows can beat it;
    it still takes one place when it is valid. The indices come best
    first, valid ones before the rest.
    """
    ranked = jnp.where(valid, fitness, jnp.inf)
    x_first = ranked.at[0].set(jnp.where(valid[0], -jnp.inf, jnp.inf))
    chosen = jnp.sort(jnp.argsort(x_first, stable=True)[:count])
    return chosen[jnp.argsort(ranked[chosen], stable=True)]


def warm_population(
    bundle: TransferBundle,
    popsize: int,
    key: PRNGKeyArray,
    s0: Array,
) -> tuple[Array, Array, Array]:
    """The population a ``warm`` switch seeds DE, SHADE and PSO with.

    The candidates are ``x`` and the archive rows. Rejected rows and rows
    bitwise equal to an earlier candidate drop out. ``x`` always takes a
    place, also when ``popsize`` archive rows are better, and the best
    of the rest take the others, up to ``popsize`` rows in total, best
    first. The gap is filled around ``x``
    with ``x + scale * N(0, I)``, where ``scale`` is sigma, or the init
    scale ``s0`` when sigma is absent. Filled rows have fitness ``+inf``:
    nothing measured them, and the caller that evaluates the population
    bills them.

    Parameters
    ----------
    bundle : TransferBundle
        What the run handed over; sanitized here.
    popsize : int
        Rows to return.
    key : PRNGKeyArray
        Key for the fill draws.
    s0 : Array
        The receiver's init scale.

    Returns
    -------
    tuple[Array, Array, Array]
        ``(rows, fitness, seeded)``: rows raveled as ``(popsize, d)``,
        their fitness, and which rows came from the bundle rather than
        the fill. With no usable location no row is seeded, and the fill
        is meaningless: a caller keeps its own population then
        (``bundle.moves_iterate`` of the sanitized bundle is false).
    """
    bundle = sanitize_warm_bundle(bundle, s0)
    x = _flat(bundle.x)
    num_dims = x.shape[0]
    points, losses, seeded = _best_points(bundle, popsize)
    scale, _ = _seed_scale(bundle, s0)
    fill = x[None] + scale * jr.normal(key, (popsize, num_dims))
    rows = jnp.where(seeded[:, None], points, fill)
    row_fitness = jnp.where(seeded, losses, jnp.inf)
    return rows, row_fitness, seeded


def _population_writer(full_write: Callable, personal_best: bool) -> Callable:
    """Seed DE, SHADE or PSO's population from the archive.

    On a jump the stored population and fitness become
    :func:`warm_population`'s rows; PSO's personal bests become the same
    rows. ``best_solution`` and ``best_fitness`` take the best of those
    rows when it is better: that can be an archive row, because ``x`` is
    the run's last point. Without a jump the receiver keeps its
    population, and only the ``full`` writer's scale write applies.
    """

    def write(bundle, opt_state, key, s0):
        opt_state = full_write(bundle, opt_state)
        population = getattr(opt_state, "population", None)
        fitness = getattr(opt_state, "fitness", None)
        if population is None or fitness is None:
            return opt_state
        jumping = jnp.asarray(bundle.moves_iterate)
        rows, row_fitness, _ = warm_population(
            bundle, population.shape[0], key, s0
        )
        fill_ok = _seed_scale(bundle, s0)[1]
        apply = jumping & fill_ok & jnp.all(jnp.isfinite(rows))
        updates = {
            "population": jnp.where(apply, rows, population).astype(
                population.dtype
            ),
            "fitness": jnp.where(apply, row_fitness, fitness).astype(
                fitness.dtype
            ),
        }
        if personal_best:
            for field, value in (
                ("population_best", rows),
                ("fitness_best", row_fitness),
            ):
                old = getattr(opt_state, field, None)
                if old is not None:
                    updates[field] = jnp.where(apply, value, old).astype(
                        old.dtype
                    )
        best = getattr(opt_state, "best_fitness", None)
        best_x = getattr(opt_state, "best_solution", None)
        if best is not None and best_x is not None:
            # Rows come best first, so row 0 is the best one handed over.
            better = jumping & (row_fitness[0] < best)
            updates["best_solution"] = jnp.where(
                better, jnp.reshape(rows[0], best_x.shape), best_x
            ).astype(best_x.dtype)
            updates["best_fitness"] = jnp.where(
                better, row_fitness[0], best
            ).astype(best.dtype)
        return opt_state.replace(**updates)

    return write


def _parents_writer(full_write: Callable) -> Callable:
    """The parents of a mutation GA from the archive (ADR 0017).

    MR15-GA, SAMR-GA and GESMR-GA mutate their stored population, and
    compare each child with a stored loss. Their ``full`` writer fills
    every row with ``x`` and ``f``. Here the distinct archive rows replace
    those copies, best first, each with its own loss. The copies of ``x``
    stay where the archive has no more rows, so an empty archive gives
    the ``full`` write. The mutation scale is the one ``full`` wrote.
    """

    def write(bundle, opt_state, key, s0):
        del key, s0
        opt_state = full_write(bundle, opt_state)
        population = getattr(opt_state, "population", None)
        fitness = getattr(opt_state, "fitness", None)
        if population is None or fitness is None:
            return opt_state
        rows, losses, seeded = _best_points(bundle, population.shape[0])
        return opt_state.replace(
            population=jnp.where(seeded[:, None], rows, population).astype(
                population.dtype
            ),
            fitness=jnp.where(seeded, losses, fitness).astype(fitness.dtype),
        )

    return write


def _incumbent_writer(full_write: Callable) -> Callable:
    """Move the point an optimizer compares or returns to onto ``x``.

    Gradientless descent and hill climbing set their mean to the best
    point *they* recorded after every generation, simulated annealing
    accepts against the loss it recorded, and iAMaLGaM counts an
    improvement against its own best loss. If a returning receiver keeps
    a better record from an older place, the search jumps back there
    after one generation, or reads every step from ``x`` as a failure.
    So on a jump the recorded point and loss become ``x`` and ``f``.
    """

    def write(bundle, opt_state, key, s0):
        del key, s0
        opt_state = full_write(bundle, opt_state)
        jumping = jnp.asarray(bundle.moves_iterate)
        updates = {}
        for field, value in (
            ("best_solution_shaped", _flat(bundle.x)),
            ("best_fitness_shaped", bundle.f),
            ("fitness", bundle.f),
        ):
            old = getattr(opt_state, field, None)
            if old is not None:
                old = jnp.asarray(old)
                updates[field] = jnp.where(jumping, value, old).astype(
                    old.dtype
                )
        return opt_state.replace(**updates) if updates else opt_state

    return write


def _trust_region_writer(
    full_write: Callable, size_field: str, size_min: float, size_max: float
) -> Callable:
    """The archive as model data and the region from sigma (TuRBO, RBF).

    On a jump ``x`` and the valid archive rows, best first, enter the
    model's ring buffer: rows already in it, or repeated, drop out, and
    at most the buffer's capacity enter, ``x`` among them. The centre
    becomes ``x`` and the
    success and failure counters reset. With a usable sigma the region's
    size (TuRBO's ``length``, the RBF searcher's ``radius``: both the
    per-coordinate width of the candidate draws) becomes sigma, clipped
    to the optimizer's own bounds. Before ADR 0016 a switch never read or
    wrote it.
    """

    def write(bundle, opt_state, key, s0):
        del key, s0
        opt_state = full_write(bundle, opt_state)
        archive = getattr(opt_state, "archive", None)
        if archive is None or getattr(opt_state, size_field, None) is None:
            return opt_state
        jumping = jnp.asarray(bundle.moves_iterate)
        capacity, num_dims = archive.shape
        x = _flat(bundle.x)
        candidates, fitness, valid = _distinct_points(bundle)
        n = candidates.shape[0]
        held = jnp.isfinite(opt_state.archive_fitness)
        known = jnp.all(candidates[:, None, :] == archive[None, :, :], axis=-1)
        valid = valid & ~jnp.any(known & held[None, :], axis=1)

        count = min(n, capacity)
        take = _x_then_best(valid, fitness, count)
        n_new = jnp.minimum(jnp.sum(valid), count)
        index = opt_state.archive_index
        slots = jnp.mod(index + jnp.arange(count), capacity)
        write_row = jnp.arange(count) < n_new
        new_archive = archive.at[slots].set(
            jnp.where(write_row[:, None], candidates[take], archive[slots])
        )
        new_fitness = opt_state.archive_fitness.at[slots].set(
            jnp.where(
                write_row, fitness[take], opt_state.archive_fitness[slots]
            )
        )
        updates = {
            "archive": new_archive.astype(archive.dtype),
            "archive_fitness": new_fitness.astype(
                opt_state.archive_fitness.dtype
            ),
            "archive_index": jnp.mod(index + n_new, capacity).astype(
                jnp.asarray(index).dtype
            ),
            "center": jnp.where(jumping, x, opt_state.center).astype(
                opt_state.center.dtype
            ),
            "center_fitness": jnp.where(
                jumping, bundle.f, opt_state.center_fitness
            ).astype(opt_state.center_fitness.dtype),
        }
        for counter in ("n_success", "n_failure"):
            old = getattr(opt_state, counter, None)
            if old is not None:
                updates[counter] = jnp.where(jumping, 0, old).astype(old.dtype)
        size = getattr(opt_state, size_field)
        sigma_ok = warm_sigma_present(bundle)
        updates[size_field] = jnp.where(
            sigma_ok, jnp.clip(bundle.sigma, size_min, size_max), size
        ).astype(size.dtype)
        return opt_state.replace(**updates)

    return write


#                                                             Shape writers
# =============================================================================


def _unit_matrix(shape: Shape) -> Array:
    """The shape as a matrix whose mean diagonal is 1.

    An optimizer that samples ``width * N(0, M)`` with it then has an RMS
    width per coordinate of exactly ``width``.
    """
    matrix = shape_matrix(shape)
    return matrix / jnp.mean(jnp.diagonal(matrix))


def _roots(matrix: Array) -> tuple[Array, Array, Array]:
    """``(vectors, roots, root matrix)`` of a positive definite matrix."""
    values, vectors = jnp.linalg.eigh(matrix)
    roots = jnp.sqrt(jnp.maximum(values, 1e-12 * values[-1]))
    return vectors, roots, (vectors * roots) @ vectors.T


def _spread(values: Array) -> Array:
    """RMS of per-coordinate widths."""
    return jnp.sqrt(jnp.mean(jnp.square(values)))


def _write_crfmnes(shape: Shape, state: PyTree, width: Array) -> dict:
    """``D`` and ``v`` of ``std² D (I + v vᵀ) D``.

    ``v`` only widens, so it takes the widest direction and never the
    narrowest. Without one the receiver keeps its own ``v``: its update
    divides by ``|v|``, so zero is not possible.
    """
    D = jnp.where(shape.has_diagonal, shape.diagonal, 1.0)
    longer = jnp.sqrt(jnp.maximum(shape.stretches[0] - 1.0, 0.0))
    v = jnp.where(
        shape.has_direction[0], longer * shape.directions[0], state.v
    )
    # Every ``tell`` rescales ``D`` so that ``D (I + v vᵀ) D`` has
    # determinant 1 and leaves ``std`` alone. Done here first, that
    # rescaling does not change the width.
    log_det = jnp.mean(jnp.log(D)) + 0.5 * jnp.log1p(jnp.sum(v**2)) / D.size
    D = D / jnp.exp(log_det)
    size = jnp.sqrt(jnp.mean(D**2 * (1.0 + v**2)))
    return {"D": D, "v": v, "std": width / size}


def _write_cov(shape: Shape, state: PyTree, width: Array) -> dict:
    """``C`` of ``std² C``, with its eigenvectors and their roots."""
    C = _unit_matrix(shape)
    vectors, roots, _ = _roots(C)
    return {"C": C, "B": vectors, "D": roots, "std": width}


def _write_root(field: str) -> Callable:
    """``M`` of ``std² M Mᵀ`` or ``B`` of ``std² Bᵀ B``."""

    def write(shape: Shape, state: PyTree, width: Array) -> dict:
        return {field: _roots(_unit_matrix(shape))[2], "std": width}

    return write


def _write_cov_diag(shape: Shape, state: PyTree, width: Array) -> dict:
    """``C``, a vector of variances, and its root ``D``."""
    D = shape.diagonal / _spread(shape.diagonal)
    return {"C": D**2, "D": D, "std": width}


def _write_std(shape: Shape, state: PyTree, width: Array) -> dict:
    """One ``std`` per coordinate."""
    return {"std": width * shape.diagonal / _spread(shape.diagonal)}


def _write_iamalgam(shape: Shape, state: PyTree, width: Array) -> dict:
    """``C`` of ``C + std² I``; the round part ``std²`` is zero.

    Its next ``tell`` sets ``std`` from its schedule again.
    """
    return {"C": width**2 * _unit_matrix(shape), "std": 0.0}


def _write_iamalgam_diag(shape: Shape, state: PyTree, width: Array) -> dict:
    """``C`` of the widths ``std + sqrt(C)``; ``std`` is zero."""
    D = shape.diagonal / _spread(shape.diagonal)
    return {"C": (width * D) ** 2, "std": 0.0}


def _any_part(shape: Shape) -> Array:
    return shape_present(shape)


def _diagonal_part(shape: Shape) -> Array:
    return shape.has_diagonal


def _widening_parts(shape: Shape) -> Array:
    return shape.has_diagonal | shape.has_direction[0]


def _width_scaled(factor: Callable) -> Callable:
    """The RMS width ``rms(std) * sqrt(mean factor)`` of a state."""
    return lambda st: _spread(st.std) * jnp.sqrt(jnp.mean(factor(st)))


SHAPE_WRITERS: dict[str, tuple[Callable, Callable, Callable]] = {
    "crfmnes": (
        _write_crfmnes,
        _widening_parts,
        _width_scaled(lambda st: st.D**2 * (1.0 + st.v**2)),
    ),
    "cmaes": (
        _write_cov,
        _any_part,
        _width_scaled(lambda st: jnp.diagonal(st.C)),
    ),
    "sepcmaes": (
        _write_cov_diag,
        _diagonal_part,
        _width_scaled(lambda st: st.C),
    ),
    "maes": (
        _write_root("M"),
        _any_part,
        _width_scaled(lambda st: jnp.sum(st.M**2, axis=1)),
    ),
    "xnes": (
        _write_root("B"),
        _any_part,
        _width_scaled(lambda st: jnp.sum(st.B**2, axis=0)),
    ),
    **dict.fromkeys(
        ("snes", "simplees", "pgpe", "des"),
        (_write_std, _diagonal_part, lambda st: _spread(st.std)),
    ),
    "iamalgamfull": (
        _write_iamalgam,
        _any_part,
        lambda st: jnp.sqrt(jnp.mean(jnp.diagonal(st.C)) + st.std**2),
    ),
    "iamalgamunivariate": (
        _write_iamalgam_diag,
        _diagonal_part,
        lambda st: _spread(st.std + jnp.sqrt(st.C)),
    ),
}
"""The evolution strategies that take a shape (ADR 0018).

Per registry name: what writes the shape fields at a given RMS width, which
parts it can hold, and the RMS width its ``_ask`` samples at.
"""


def _shape_writer(full_write: Callable, name: str) -> Callable:
    """``full``, then the sender's shape at the same RMS width.

    On a jump with a part that the receiver can hold, its shape fields are
    replaced, also when it returns with a shape of its own. The RMS width
    per coordinate is then sigma, or the receiver's own when the bundle has
    no sigma. Otherwise the ``full`` write stands.
    """
    fields_of, holds, width_of = SHAPE_WRITERS[name]

    def write(bundle, opt_state, key, s0):
        del key, s0
        written = full_write(bundle, opt_state)
        width = jnp.where(
            warm_sigma_present(bundle), bundle.sigma, width_of(opt_state)
        )
        fields = fields_of(bundle.shape, written, width)
        use = jnp.asarray(bundle.moves_iterate) & holds(bundle.shape)
        for value in fields.values():
            use = use & jnp.all(jnp.isfinite(value))
        return written.replace(
            **{
                name: _where(
                    use,
                    jnp.broadcast_to(value, jnp.shape(getattr(written, name))),
                    jnp.asarray(getattr(written, name)),
                )
                for name, value in fields.items()
            }
        )

    return write


def _start_at_mean(writer: Callable) -> Callable:
    """Centre a distribution optimizer on the sender's mean.

    ``writer`` centres it on ``x``, a sample of the sender's last
    generation. When the bundle holds a mean and the switch moves the
    iterate, the search starts at that mean instead. Only the ``mean``
    field changes: a point that the optimizer stores with a loss
    (gradientless descent, hill climbing, simulated annealing, iAMaLGaM)
    stays ``x`` with ``f``, because nothing measured the loss at the mean.
    """

    def write(bundle, opt_state, key, s0):
        opt_state = writer(bundle, opt_state, key, s0)
        use = jnp.asarray(bundle.moves_iterate) & warm_mean_present(bundle)
        mean = jnp.asarray(opt_state.mean)
        new = jnp.reshape(_flat(bundle.mean), mean.shape)
        return opt_state.replace(
            mean=jnp.where(use, new, mean).astype(mean.dtype)
        )

    return write


#                                                                  Registry
# =============================================================================

WARM_WRITERS: dict[str, str] = {
    **dict.fromkeys(ADAM_FAMILY, "adam"),
    "rmsprop": "rmsprop",
    "rprop": "rprop",
    "lars": "lars",
    "lbfgs": "lbfgs",
    "bfgs": "bfgs",
    "dfp": "dfp",
    "trustconstr": "trustconstr",
    "ipopt": "ipopt",
    "nonlinearcg": "nonlinearcg",
    "differentialevolution": "population",
    "shade": "population",
    "pso": "population_best",
    **dict.fromkeys(("mr15ga", "samrga", "gesmrga"), "parents"),
    **dict.fromkeys(SHAPE_WRITERS, "shape"),
    **dict.fromkeys(
        ("gradientlessdescent", "hillclimbing", "simulatedannealing"),
        "incumbent",
    ),
    "turbo": "turbo",
    "rbftrustregion": "rbftrustregion",
}
"""Registry names with a class-specific ``warm`` writer, and which one.

Every other optimizer gets the generic writer: its ``full`` writer on
the sanitized bundle, plus the momentum and previous-gradient reset for
a gradient optimizer.
"""


def build_warm_write_fn(
    name: str,
    family: str,
    hyperparameters: dict | None = None,
    ravel_fn: Callable | None = None,
) -> WarmWriteFunction:
    """Bind one optimizer's ``warm`` writer at construction time (ADR 0016).

    Parameters
    ----------
    name : str
        Registry name; normalised here.
    family : str
        One of :data:`~l2co_optimizers._src.core.state_transfer.FAMILIES`.
    hyperparameters : dict or None, optional
        The hyperparameters the optimizer was built with, as for
        :func:`~l2co_optimizers._src.core.state_transfer.build_transfer_fns`.
    ravel_fn : Callable or None, optional
        The algorithm's ``_ravel_solution``; required for a
        distribution ES, as for its ``full`` writer.

    Returns
    -------
    WarmWriteFunction
        ``warm_write_fn(bundle, opt_state, key, s0) -> opt_state``.
    """
    name = normalize_key(name)
    hyperparameters = dict(hyperparameters or {})
    _, full_write = build_transfer_fns(name, family, hyperparameters, ravel_fn)
    learning_rate = hyperparameters.get("learning_rate", 1.0)
    if not isinstance(learning_rate, (int, float)):
        learning_rate = 1.0
    kind = WARM_WRITERS.get(name)

    if kind == "adam":
        writer = _adam_writer(
            full_write,
            learning_rate,
            hyperparameters.get("b1", 0.9),
            hyperparameters.get("b2", 0.999),
            infinity_norm=name in ("adamax", "adamaxw"),
        )
    elif kind == "rmsprop":
        writer = _rmsprop_writer(full_write, learning_rate)
    elif kind == "rprop":
        writer = _rprop_writer(
            full_write,
            hyperparameters.get("min_step_size", 1e-6),
            hyperparameters.get("max_step_size", 50.0),
        )
    elif kind == "lars":
        # LARS applies its learning rate before its momentum trace, so
        # the trace is the step itself. The ``full`` writer multiplies
        # it by the rate once more, a factor of 1/lr off; under ``warm``
        # the step is measured as it is.
        writer = _generic_gradient(make_write_gradient(1.0), name)
    elif kind == "lbfgs":
        writer = _lbfgs_writer()
    elif kind in ("bfgs", "dfp"):
        writer = _optimistix_writer(kind)
    elif kind == "nonlinearcg":
        writer = _nonlinearcg_writer(
            full_write, hyperparameters.get("method", "polak_ribiere")
        )
    elif kind == "shape":
        if name in ("iamalgamfull", "iamalgamunivariate"):
            # They also compare against a best point of their own.
            incumbent = _incumbent_writer(full_write)
            writer = _shape_writer(
                lambda bundle, opt_state: incumbent(
                    bundle, opt_state, None, None
                ),
                name,
            )
        else:
            writer = _shape_writer(full_write, name)
    elif kind == "parents":
        writer = _parents_writer(full_write)
    elif kind == "trustconstr":
        from l2co_optimizers._src.trust_constr import warm_seed

        writer = _module_writer(warm_seed)
    elif kind == "ipopt":
        from l2co_optimizers._src.ipopt_port import warm_seed

        writer = _module_writer(warm_seed)
    elif kind in ("population", "population_best"):
        writer = _population_writer(
            full_write, personal_best=kind == "population_best"
        )
    elif kind == "incumbent":
        writer = _incumbent_writer(full_write)
    elif kind == "turbo":
        writer = _trust_region_writer(
            full_write,
            "length",
            hyperparameters.get("length_min", 0.5**7),
            hyperparameters.get("length_max", 1.6),
        )
    elif kind == "rbftrustregion":
        writer = _trust_region_writer(
            full_write,
            "radius",
            hyperparameters.get("radius_min", 1e-3),
            hyperparameters.get("radius_max", 1.6),
        )
    elif family == FAMILY_GRADIENT:
        writer = _generic_gradient(full_write, name)
    else:

        def writer(bundle, opt_state, key, s0):
            del key, s0
            return full_write(bundle, opt_state)

    if transfer_spec_for(name, family).writer == "distribution":
        writer = _start_at_mean(writer)

    def warm_write(
        bundle: TransferBundle,
        opt_state: PyTree,
        key: PRNGKeyArray,
        s0: Array,
    ) -> PyTree:
        return writer(sanitize_warm_bundle(bundle, s0), opt_state, key, s0)

    return warm_write


# =============================================================================
