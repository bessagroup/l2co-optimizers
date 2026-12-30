"""The search shape every optimizer reads into and writes from (ADR 0012).

A shape says how much wider a search is along some directions than along
others, with the overall size removed. This module holds the layout
(:class:`Shape`) and what a ``warm`` switch needs to hand one over (ADR
0018): the matrix it stands for, the checks, and the evidence gate. The
readers per optimizer are in :mod:`switch_ports`, the reader for step
pairs in :mod:`secant_pairs`, and the writers in ``_src/warm_transfer.py``.

It imports nothing from this package, because
:class:`~l2co_optimizers._src.core.state_transfer.TransferBundle` carries
a :class:`Shape`.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

import dataclasses

# Third-party
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

__all__ = [
    "DIRECTION_THRESHOLD",
    "EIGENVALUE_FLOOR",
    "Shape",
    "gate_shape",
    "normalize_shape",
    "sanitize_shape",
    "shape_matrix",
    "shape_present",
]

#: A direction is reported only if its stretch differs from 1 by more
#: than this factor. Provisional: ADR 0012's slope test fixes it.
DIRECTION_THRESHOLD = 1.5

#: Eigenvalues below this fraction of the largest are floored before a
#: shape is formed: "not curved upward" is treated as "very flat"
#: (ADR 0012).
EIGENVALUE_FLOOR = 1e-6


class Shape(eqx.Module):
    """A search shape in the one unit every optimizer reads into.

    The shape is ``D (I + sum_i (s_i - 1) u_i u_iᵀ) D`` with determinant
    1 -- the geometric mean of its stretches is 1, so it carries no size
    -- and :attr:`scale` is the width it pairs with: ``scale²`` times the
    shape is the covariance-like spread the optimizer searches with.
    ``u_0`` is the widest direction relative to the diagonal and ``u_1``
    the narrowest; both are unit vectors after scaling by the diagonal.
    See ADR 0012.

    :attr:`scale` is a geometric-mean width. The scale readers in
    :mod:`state_transfer` report an RMS width instead, which on an
    ill-conditioned search can be orders of magnitude larger; only this
    one pairs with a determinant-1 shape.

    Attributes
    ----------
    scale : Float[Array, ""]
        Geometric-mean width the shape pairs with.
    diagonal : Float[Array, " d"]
        ``D``, a length-like factor per coordinate. All ones when the
        diagonal was not measured.
    directions : Float[Array, "2 d"]
        The widest and the narrowest direction.
    stretches : Float[Array, " 2"]
        Their stretches relative to the diagonal: ``>= 1`` for the
        widest, ``<= 1`` for the narrowest, exactly 1 where absent.
    has_diagonal : Bool[Array, ""]
        Whether the diagonal was measured.
    has_direction : Bool[Array, " 2"]
        Whether each direction was found.
    """

    scale: Float[Array, ""]
    diagonal: Float[Array, " d"]
    directions: Float[Array, "2 d"]
    stretches: Float[Array, " 2"]
    has_diagonal: Bool[Array, ""]
    has_direction: Bool[Array, " 2"]

    @classmethod
    def neutral(cls, num_dims: int, scale: Float[Array, ""]) -> Shape:
        """The shape with no preferred direction, at ``scale``.

        Parameters
        ----------
        num_dims : int
            Dimensionality.
        scale : Float[Array, ""]
            Width it pairs with.

        Returns
        -------
        Shape
            Every stretch equal to 1.
        """
        return cls(
            scale=jnp.asarray(scale, dtype=float),
            diagonal=jnp.ones(num_dims),
            directions=jnp.zeros((2, num_dims)),
            stretches=jnp.ones(2),
            has_diagonal=jnp.asarray(False),
            has_direction=jnp.zeros(2, dtype=bool),
        )

    def distance(self, offset: Float[Array, " d"]) -> Float[Array, ""]:
        """How far ``offset`` reaches, in this shape's own widths.

        The Mahalanobis distance in the shape's metric at :attr:`scale`,
        divided by ``sqrt(d)`` so that it is per coordinate, like a
        scale: for a neutral shape it is the RMS of ``offset`` over the
        scale. Along a direction the shape says is wide the same offset
        counts for less, across it for more (l2co ADR 0022).

        Parameters
        ----------
        offset : Float[Array, " d"]
            Flat displacement from where the shape was measured.

        Returns
        -------
        Float[Array, ""]
            Distance in widths.
        """
        y = jnp.ravel(offset) / (self.scale * self.diagonal)
        along = self.directions @ y
        # (I + sum (s - 1) u uᵀ)⁻¹ = I + sum (1/s - 1) u uᵀ, the u_i
        # being orthonormal.
        correction = jnp.where(
            self.has_direction, (1.0 / self.stretches - 1.0) * along**2, 0.0
        )
        squared = jnp.sum(y**2) + jnp.sum(correction)
        return jnp.sqrt(jnp.maximum(squared, 0.0) / y.shape[0])


def shape_present(shape: Shape) -> Bool[Array, ""]:
    """Whether the shape has at least one part.

    Parameters
    ----------
    shape : Shape
        The shape.

    Returns
    -------
    Bool[Array, ""]
        Scalar boolean.
    """
    return shape.has_diagonal | jnp.any(shape.has_direction)


def shape_matrix(shape: Shape) -> Float[Array, "d d"]:
    """The shape as a matrix, ``D (I + sum_i (s_i - 1) u_i u_iᵀ) D``.

    Parameters
    ----------
    shape : Shape
        The shape.

    Returns
    -------
    Float[Array, "d d"]
        A symmetric matrix; the identity for a neutral shape.
    """
    extra = jnp.where(shape.has_direction, shape.stretches - 1.0, 0.0)
    core = jnp.eye(shape.diagonal.shape[0]) + jnp.einsum(
        "i,ij,ik->jk", extra, shape.directions, shape.directions
    )
    return shape.diagonal[:, None] * core * shape.diagonal[None, :]


def normalize_shape(shape: Shape) -> Shape:
    """Fill absent parts with their neutral values, at determinant 1.

    Without its diagonal a shape has ``D = c I``, and without a direction
    that stretch is 1. The size that the determinant had goes into
    :attr:`Shape.scale`, so ``scale² * matrix`` does not change where
    every part is present.

    Parameters
    ----------
    shape : Shape
        The shape, with its presence flags set.

    Returns
    -------
    Shape
        The same shape with determinant 1.
    """
    num_dims = shape.diagonal.shape[0]
    log_d = jnp.log(jnp.where(shape.has_diagonal, shape.diagonal, 1.0))
    stretches = jnp.where(shape.has_direction, shape.stretches, 1.0)
    directions = jnp.where(shape.has_direction[:, None], shape.directions, 0.0)
    half_log_mean = (
        jnp.sum(log_d) + 0.5 * jnp.sum(jnp.log(stretches))
    ) / num_dims
    return dataclasses.replace(
        shape,
        scale=shape.scale * jnp.exp(half_log_mean),
        diagonal=jnp.exp(log_d - half_log_mean),
        directions=directions,
        stretches=stretches,
    )


def gate_shape(
    shape: Shape,
    diagonal: Bool[Array, ""],
    direction: Bool[Array, ""] | Bool[Array, " 2"],
) -> Shape:
    """Keep only the parts with enough evidence.

    A direction is relative to the diagonal. If the diagonal was measured
    but is not kept, the directions therefore go too.

    Parameters
    ----------
    shape : Shape
        What a reader returned.
    diagonal, direction : Bool[Array, ""]
        Whether the diagonal, and the directions, have enough evidence.

    Returns
    -------
    Shape
        The kept parts, at determinant 1.
    """
    kept = shape.has_diagonal & diagonal
    orphaned = shape.has_diagonal & ~kept
    return normalize_shape(
        dataclasses.replace(
            shape,
            has_diagonal=kept,
            has_direction=shape.has_direction & direction & ~orphaned,
        )
    )


def sanitize_shape(shape: Shape) -> Shape:
    """Replace every unusable part of a shape by absence (ADR 0018).

    * The diagonal needs every entry finite and positive. If a diagonal
      that is flagged present fails this, the directions go too, because
      they are relative to it.
    * A direction needs finite entries that are not all zero, and a
      finite stretch on its own side of 1: at least 1 for the widest, at
      most 1 and positive for the narrowest. A kept direction is scaled
      to unit length, so the matrix is positive definite.
    * A scale that is not finite and positive becomes 1. No ``warm``
      writer reads it.

    Parameters
    ----------
    shape : Shape
        What crossed the switch.

    Returns
    -------
    Shape
        A usable shape, at determinant 1. Sanitizing twice gives the same
        shape up to rounding.
    """
    diagonal_ok = jnp.all(
        jnp.isfinite(shape.diagonal) & (shape.diagonal > 0.0)
    )
    norms = jnp.linalg.norm(shape.directions, axis=1)
    s = shape.stretches
    side = jnp.stack([s[0] >= 1.0, (s[1] > 0.0) & (s[1] <= 1.0)])
    direction_ok = jnp.isfinite(norms) & (norms > 0.0) & jnp.isfinite(s) & side
    safe = jnp.where(direction_ok, norms, 1.0)
    scale_ok = jnp.isfinite(shape.scale) & (shape.scale > 0.0)
    return gate_shape(
        dataclasses.replace(
            shape,
            scale=jnp.where(scale_ok, shape.scale, 1.0),
            directions=shape.directions / safe[:, None],
        ),
        diagonal_ok,
        direction_ok,
    )


# =============================================================================
