"""Step pairs: curvature from an archive, and a shape from a memory.

A step pair ``(s, y)`` is a step and the change in gradient along it. It
measures the curvature of the function in that direction, whatever chose
the step. Two parts of the ``warm`` transfer state use pairs (ADR 0017):

* :func:`warm_secant_pairs` builds pairs from the gradients in the
  archive, for the quasi-Newton receivers;
* :func:`shape_from_pairs` turns pairs into a
  :class:`~l2co_optimizers._src.core.shape.Shape` (ADR 0012, "Shapes from
  step pairs"), for a sender that stores pairs (L-BFGS).

Both keep a pair only if it passes :func:`usable_pairs`.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

import dataclasses
from typing import NamedTuple

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Bool, Float, Int, PyTree

# Local
from l2co_optimizers._src.core.shape import (
    DIRECTION_THRESHOLD,
    EIGENVALUE_FLOOR,
    Shape,
    normalize_shape,
)
from l2co_optimizers._src.core.state_transfer import (
    TransferBundle,
    _flat,
    _rows_finite,
    flat_rows,
    warm_archive_rows,
    warm_pair_present,
)

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

__all__ = [
    "SecantPairs",
    "inverse_update",
    "shape_from_pairs",
    "usable_pairs",
    "warm_secant_pairs",
    "with_newest_pair",
]

#: Smallest cosine between a step and its gradient change. Below it the
#: curvature along the step is rounding error or negative.
PAIR_COSINE_MIN = 1e-8

#: Shortest step, relative to ``max(|x|, 1)``, whose gradient change is
#: more than rounding error (ADR 0012).
PAIR_STEP_MIN = 1e-8

#: Pairs a fitted diagonal needs, and the largest relative residual
#: ``|Y - S diag(h)| / |Y|`` it may leave. ADR 0012 planned 0.5, which let
#: a wrong diagonal through on a rotated function (ADR 0018).
DIAGONAL_MIN_PAIRS = 3
DIAGONAL_MAX_RESIDUAL = 0.25


class SecantPairs(NamedTuple):
    """Up to ``m`` step pairs, oldest first.

    Attributes
    ----------
    s, y : Float[Array, "m d"]
        The steps and their gradient changes, raveled. Rows from
        :attr:`count` on are zero.
    count : Int[Array, ""]
        How many rows hold a pair.
    """

    s: Float[Array, "m d"]
    y: Float[Array, "m d"]
    count: Int[Array, ""]


def usable_pairs(
    s: Float[Array, "m d"], y: Float[Array, "m d"], x: Float[Array, " d"]
) -> Bool[Array, " m"]:
    """Which rows are pairs that measure positive curvature.

    A row needs finite entries, ``s'y > 1e-8 |s| |y|``, and a step longer
    than ``1e-8 max(|x|, 1)`` (ADR 0012).

    Parameters
    ----------
    s, y : Float[Array, "m d"]
        Steps and gradient changes.
    x : Float[Array, " d"]
        A point near them, for the size of a rounding error.

    Returns
    -------
    Bool[Array, " m"]
        One flag per row.
    """
    s_norm = jnp.linalg.norm(s, axis=1)
    y_norm = jnp.linalg.norm(y, axis=1)
    finite = jnp.isfinite(s_norm) & jnp.isfinite(y_norm)
    curved = jnp.sum(s * y, axis=1) > PAIR_COSINE_MIN * s_norm * y_norm
    shortest = PAIR_STEP_MIN * jnp.maximum(jnp.linalg.norm(x), 1.0)
    return finite & curved & (s_norm > shortest)


#                                                       Pairs from an archive
# =============================================================================


def warm_secant_pairs(bundle: TransferBundle, limit: int) -> SecantPairs:
    """The pairs a ``warm`` bundle holds, oldest first (ADR 0017).

    The archive rows that have a gradient are ordered by the time of their
    evaluation (``archive_order``), and the differences of neighbors are
    pairs. If one of these rows has no time, the order is from the worst
    loss to the best, which for a descent method is close to it. The
    archive holds the best rows and not the last ones, so a pair can still
    span an evaluation that is missing. The bundle's own
    secant pair comes last, as the newest. An archive pair equal to it
    drops out, and so does every pair that :func:`usable_pairs` rejects.
    If more than ``limit`` pairs remain, the newest ones stay.

    Rows without a gradient, from a population optimizer, give no pair.
    The result is then the bundle's own pair, or nothing.

    Parameters
    ----------
    bundle : TransferBundle
        A bundle from
        :func:`~l2co_optimizers._src.core.state_transfer.sanitize_warm_bundle`.
    limit : int
        Static. The most pairs to return, and the number of rows.

    Returns
    -------
    SecantPairs
        ``limit`` rows, of which the first ``count`` hold a pair.
    """
    x = _flat(bundle.x)
    has_row = warm_archive_rows(bundle)
    k = has_row.shape[0]
    points = flat_rows(bundle.archive_x, k)
    grads = flat_rows(bundle.archive_g, k)
    has_grad = has_row & _rows_finite(bundle.archive_g)
    timed = jnp.all(jnp.isfinite(bundle.archive_order) | ~has_grad)
    rank = jnp.where(timed, bundle.archive_order, -bundle.archive_f)
    order = jnp.argsort(jnp.where(has_grad, rank, jnp.inf), stable=True)
    points, grads = points[order], grads[order]
    s = jnp.diff(points, axis=0)
    y = jnp.diff(grads, axis=0)
    neighbors = jnp.arange(1, max(k, 1)) < jnp.sum(has_grad)
    keep = neighbors & usable_pairs(s, y, x)

    last_s, last_y = _flat(bundle.last_step), _flat(bundle.last_grad_change)
    # The last step is there too when both of its ends are archive rows. In
    # the order by loss its sign is the other one when the step failed.
    repeated = jnp.all((s == last_s) & (y == last_y), axis=1) | jnp.all(
        (s == -last_s) & (y == -last_y), axis=1
    )
    s = jnp.concatenate([s, last_s[None]])
    y = jnp.concatenate([y, last_y[None]])
    keep = jnp.append(keep & ~repeated, warm_pair_present(bundle))

    # The newest ``limit`` pairs, moved to the front in order.
    newer = jnp.cumsum(keep[::-1])[::-1]
    keep = keep & (newer <= limit)
    front = jnp.argsort(~keep, stable=True)[:limit]
    pad = limit - front.shape[0]
    mask = keep[front][:, None]

    def rows(values):
        kept = jnp.where(mask, values[front], 0.0)
        return jnp.concatenate([kept, jnp.zeros((pad, x.shape[0]))])

    return SecantPairs(rows(s), rows(y), jnp.sum(keep))


def with_newest_pair(bundle: TransferBundle) -> TransferBundle:
    """The bundle with an absent secant pair filled from the archive.

    The bundle's own pair stays when it is usable. Otherwise the newest
    pair of :func:`warm_secant_pairs` takes its place, if there is one.

    Parameters
    ----------
    bundle : TransferBundle
        A sanitized bundle.

    Returns
    -------
    TransferBundle
        The bundle, whose ``last_step`` and ``last_grad_change`` are still
        NaN when no pair exists.
    """
    s, y, count = warm_secant_pairs(bundle, 1)
    fill = (count > 0) & ~warm_pair_present(bundle)

    def filled(flat: Array, old: PyTree) -> PyTree:
        _, unravel = ravel_pytree(old)
        flat = jnp.where(fill, flat, _flat(old))
        return unravel(flat.astype(ravel_pytree(old)[0].dtype))

    return eqx.tree_at(
        lambda b: (b.last_step, b.last_grad_change),
        bundle,
        (
            filled(s[0], bundle.last_step),
            filled(y[0], bundle.last_grad_change),
        ),
    )


#                                                        A shape from pairs
# =============================================================================


def inverse_update(
    H: Float[Array, "d d"], s: Float[Array, " d"], y: Float[Array, " d"]
) -> Float[Array, "d d"]:
    """The BFGS update of an inverse Hessian ``H`` with the pair ``(s, y)``."""
    rho = 1.0 / jnp.dot(s, y)
    left = jnp.eye(H.shape[0], dtype=H.dtype) - rho * jnp.outer(s, y)
    return left @ H @ left.T + rho * jnp.outer(s, s)


def shape_from_pairs(
    s: Float[Array, "m d"], y: Float[Array, "m d"], x: Float[Array, " d"]
) -> Shape:
    """The search shape that step pairs describe (ADR 0012, ADR 0018).

    The diagonal is fitted per coordinate, ``h_j = sum_i s_ij y_ij /
    sum_i s_ij²``. It counts as measured with at least three pairs, every
    ``h_j`` positive and a relative residual below 0.25, so a function
    whose valleys are not aligned with the axes switches it off.

    The directions are the extreme eigenvectors of the inverse Hessian
    that the pairs build, after scaling by the diagonal: BFGS updates in
    order, from a multiple of the identity. That matrix is positive
    definite whatever the pairs are, where a direct fit of the curvature
    in the span of nearly parallel steps is not. The widest direction has
    the largest eigenvalue and the narrowest the smallest. Their
    stretches are relative to the diagonal, or without one to the
    geometric mean of all eigenvalues.

    The evidence is in the pairs, so no rate is needed: with too few of
    them the parts are absent. The cost is linear in ``d``, because the
    matrix differs from a multiple of the identity only in the span of
    the steps and gradient changes.

    Parameters
    ----------
    s, y : Float[Array, "m d"]
        Steps and gradient changes, oldest first. Rows that
        :func:`usable_pairs` rejects, such as an empty row of zeros, do
        not count.
    x : Float[Array, " d"]
        A point near them.

    Returns
    -------
    Shape
        At the scale the pairs were measured at: the geometric mean of
        their RMS step lengths.
    """
    num_dims = x.shape[0]
    keep = usable_pairs(s, y, x)
    count = jnp.sum(keep)
    some = count > 0
    s = jnp.where(keep[:, None], s, 0.0)
    y = jnp.where(keep[:, None], y, 0.0)

    def log_mean(values):
        logs = jnp.log(jnp.where(keep, values, 1.0))
        return jnp.exp(jnp.sum(logs) / jnp.maximum(count, 1))

    scale = log_mean(jnp.linalg.norm(s, axis=1) / jnp.sqrt(num_dims))

    # The diagonal.
    moved = jnp.sum(s**2, axis=0)
    h = jnp.sum(s * y, axis=0) / jnp.where(moved > 0.0, moved, 1.0)
    residual = jnp.linalg.norm(y - s * h) / jnp.where(
        some, jnp.linalg.norm(y), 1.0
    )
    has_diagonal = (
        (count >= DIAGONAL_MIN_PAIRS)
        & jnp.all(jnp.isfinite(h) & (h > 0.0))
        & (residual < DIAGONAL_MAX_RESIDUAL)
    )
    h = jnp.where(has_diagonal, h, 1.0)
    h = jnp.maximum(h, EIGENVALUE_FLOOR * jnp.max(h))
    diagonal = 1.0 / jnp.sqrt(h)

    # The inverse Hessian of the pairs, in an orthonormal basis of their
    # span. Outside it, the matrix is ``start * I``.
    s, y = s / diagonal, y * diagonal
    basis, _ = jnp.linalg.qr(jnp.concatenate([s, y]).T)
    inside_s, inside_y = s @ basis, y @ basis
    # Each pair bounds the inverse curvature by s'y / y'y and s's / s'y;
    # the start is between the two, averaged over the pairs.
    ratio = jnp.linalg.norm(s, axis=1) / jnp.where(
        keep, jnp.linalg.norm(y, axis=1), 1.0
    )
    start = log_mean(ratio)
    inner = basis.shape[1]

    def update(H, pair):
        use, one_s, one_y = pair
        # A stand-in keeps the unused branch finite.
        one_s = jnp.where(use, one_s, 1.0)
        one_y = jnp.where(use, one_y, 1.0)
        return jnp.where(use, inverse_update(H, one_s, one_y), H), None

    H, _ = jax.lax.scan(
        update, start * jnp.eye(inner), (keep, inside_s, inside_y)
    )
    finite = some & jnp.all(jnp.isfinite(H))
    H = jnp.where(finite, 0.5 * (H + H.T), jnp.eye(inner))
    values, vectors = jnp.linalg.eigh(H)
    values = jnp.maximum(values, EIGENVALUE_FLOOR * values[-1])
    middle = jnp.exp(
        (jnp.sum(jnp.log(values)) + (num_dims - inner) * jnp.log(start))
        / num_dims
    )
    middle = jnp.where(has_diagonal, 1.0, middle)
    stretches = jnp.stack([values[-1], values[0]]) / middle
    present = (
        (num_dims > 1)
        & finite
        & jnp.stack(
            [
                stretches[0] > DIRECTION_THRESHOLD,
                stretches[1] < 1.0 / DIRECTION_THRESHOLD,
            ]
        )
    )
    shape = normalize_shape(
        Shape(
            scale=scale,
            diagonal=diagonal,
            directions=(basis @ vectors[:, jnp.array([-1, 0])]).T,
            stretches=stretches,
            has_diagonal=has_diagonal,
            has_direction=present,
        )
    )
    return dataclasses.replace(shape, scale=scale)


# =============================================================================
