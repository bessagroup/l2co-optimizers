"""Step pairs: the curvature that the archive of a run holds (ADR 0017).

A step pair ``(s, y)`` is a step and the change in gradient along it. It
measures the curvature of the function in that direction, whatever chose
the step. :func:`warm_secant_pairs` builds pairs from the gradients in the
archive of a ``warm`` bundle, for the quasi-Newton receivers. A pair counts
only if it passes :func:`usable_pairs`.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

from typing import NamedTuple

# Third-party
import equinox as eqx
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Bool, Float, Int, PyTree

# Local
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

    The archive rows that have a gradient are ordered from the worst loss
    to the best. The differences of neighbors are pairs: for a descent
    method that order is close to the order in time. The bundle's own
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
    order = jnp.argsort(
        jnp.where(has_grad, -bundle.archive_f, jnp.inf), stable=True
    )
    points, grads = points[order], grads[order]
    s = jnp.diff(points, axis=0)
    y = jnp.diff(grads, axis=0)
    neighbors = jnp.arange(1, max(k, 1)) < jnp.sum(has_grad)
    keep = neighbors & usable_pairs(s, y, x)

    last_s, last_y = _flat(bundle.last_step), _flat(bundle.last_grad_change)
    # The last step went from the second best row to the best one, or the
    # other way round when it failed; both signs are the same pair.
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


def inverse_update(
    H: Float[Array, "d d"], s: Float[Array, " d"], y: Float[Array, " d"]
) -> Float[Array, "d d"]:
    """The BFGS update of an inverse Hessian ``H`` with the pair ``(s, y)``."""
    rho = 1.0 / jnp.dot(s, y)
    left = jnp.eye(H.shape[0], dtype=H.dtype) - rho * jnp.outer(s, y)
    return left @ H @ left.T + rho * jnp.outer(s, s)


# =============================================================================
