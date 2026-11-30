"""
The exact Hessian for the JAX ports of solver-owned loops.

``trustconstr`` (ADR 0013) and ``ipopt`` (ADR 0014) run as JAX ports on a
task without a box. With ``hessian="exact"`` each takes ``jax.hessian`` of
the loss itself (ADR 0007): on the registry path at the step's own sample,
on the switching path from the loss it was built on, since a switching
loop hands a gradient optimizer only the loss and the gradient.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

from collections.abc import Callable
from typing import Any

# Third-party
import jax
import jax.random as jr
from jaxtyping import Array, Float, PyTree

# Local
from l2co_optimizers._src.core.typing import LossFunction
from l2co_optimizers._src.scipy_implementations import _loss_at

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

HessianFn = Callable[[Float[Array, " n"]], Float[Array, "n n"]]


def checked_hessian(loss_at: Callable[..., Array]) -> Callable[..., Array]:
    """``jax.hessian(loss_at)``, refusing a loss JAX cannot differentiate
    twice with ADR 0007's message, at trace time."""
    hessian = jax.hessian(loss_at)

    def hessian_at(*args: Any) -> Array:
        try:
            return hessian(*args)
        except Exception as error:
            raise ValueError(
                "hessian='exact' takes jax.hessian of the loss, and this "
                "loss cannot be differentiated twice. A loss computed "
                "outside JAX must supply its own second derivatives "
                f"(ADR 0007). JAX said: {error}"
            ) from error

    return hessian_at


def parts_hessian_fn(
    model: PyTree,
    loss_fn: LossFunction,
    pass_rng: bool,
    *,
    name: str,
    adr: str,
) -> HessianFn:
    """The exact Hessian for the parts path, from the loss it was built on.

    The loss is taken without a sample. A stochastic loss is refused: its
    Hessian would belong to another draw than the loss and gradient.

    Parameters
    ----------
    model, loss_fn, pass_rng
        As ``optimizer_parts`` received them.
    name : str
        The registry name, for the error message.
    adr : str
        The ADR that decided it, for the error message.

    Raises
    ------
    ValueError
        If ``pass_rng`` is set.
    """
    if pass_rng:
        raise ValueError(
            f"{name} with hessian='exact' cannot run on a stochastic loss "
            "(pass_rng=True) inside a switching menu: its Hessian would "
            f"come from another draw than the loss and gradient ({adr})."
        )
    loss_at = _loss_at(model, loss_fn, False, (None, None))
    key = jr.PRNGKey(0)  # unused: the loss takes no key
    return checked_hessian(lambda x: loss_at(x, {}, key))
