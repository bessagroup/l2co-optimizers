"""Population-size defaults and resolution for optimizer factories.

A factory's ``popsize`` argument is a
:data:`~l2co_optimizers._src.core.typing.PopSize`: either a literal ``int``
or a callable deriving one from the problem dimensionality. The
callables here are the built-in defaults, and :func:`resolve_popsize`
turns either form into a concrete ``int``.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

import math

# Third-party
import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import PyTree

# Local
from l2co_optimizers._src.core.typing import PopSize

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================


def count_parameters(model: PyTree) -> int:
    """Count the trainable (inexact-array) parameters of a model.

    The dimensionality the popsize defaults are driven by, derived
    from the model a factory is handed.

    Parameters
    ----------
    model : PyTree
        Model whose inexact-array (floating-point) leaves are counted.

    Returns
    -------
    int
        Total number of trainable parameters.
    """
    return sum(
        p.size
        for p in jtu.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    )


def variable_popsize(dimensionality: int) -> int:
    """EvoSax-style default population size, ``int(4 + 3 * log(d))``.

    This is the value that ``evosax`` itself uses when no population
    size is provided to a distribution- or population-based algorithm.

    Parameters
    ----------
    dimensionality : int
        Problem dimensionality ``d`` (:func:`count_parameters` of the
        model).

    Returns
    -------
    int
        Heuristic population size for ``d``.
    """
    return int(4 + 3 * jnp.log(dimensionality))


def variable_popsize_even(dimensionality: int) -> int:
    """:func:`variable_popsize` rounded up to the nearest even number.

    Several EvoSax distribution-based algorithms require an even
    population size. The antithetic / mirrored-sampling strategies (ARS,
    ASEBO, CR_FM_NES, GuidedES, NoiseReuseES, OpenES, PersistentES, PGPE)
    ``assert population_size % 2 == 0`` at construction, and ESMC silently
    emits ``popsize - 1`` candidates for an odd population size — which
    then mismatches the ``popsize``-shaped buffers downstream. This
    variant is their default so they run for any dimensionality
    (``variable_popsize`` is odd whenever ``int(4 + 3 * log(d))`` is odd,
    e.g. ``d == 3`` gives ``7``).

    Parameters
    ----------
    dimensionality : int
        Problem dimensionality ``d``.

    Returns
    -------
    int
        :func:`variable_popsize` for ``d``, rounded up to the nearest
        even integer.
    """
    popsize = variable_popsize(dimensionality)
    return popsize + (popsize % 2)


def shade_popsize(dimensionality: int) -> int:
    """:func:`variable_popsize` floored at 10, for SHADE.

    SHADE samples the greediness of its current-to-pbest/1 mutation as
    ``p_i ~ U[2 / NP, 0.2]`` (Sun et al. 2020, Eqs. 5-6), which is only
    a well-defined range for ``NP >= 10``. The paper-scale ``NP = 100``
    remains available via the ``popsize`` hyperparameter.

    Parameters
    ----------
    dimensionality : int
        Problem dimensionality ``d``.

    Returns
    -------
    int
        ``max(10, int(4 + 3 * log(d)))``.
    """
    return max(10, variable_popsize(dimensionality))


def resolve_popsize(
    popsize: PopSize, model: PyTree, factor: float | None = None
) -> int:
    """Coerce a :data:`PopSize` (int or callable) to a concrete ``int``.

    Parameters
    ----------
    popsize : int or Callable[[int], int]
        Either a literal population size or a callable that derives one
        from the dimensionality (e.g. :func:`variable_popsize`).
    model : PyTree
        Model whose :func:`count_parameters` is passed to ``popsize``
        when it is callable.
    factor : float or None, optional
        A multiple of the default population size, the
        ``popsize_factor`` hyperparameter. ``None`` (the default) keeps
        ``popsize`` as it is. Otherwise ``popsize`` must be the callable
        default, and the result is :func:`scale_popsize` of it.

    Returns
    -------
    int
        The resolved population size.

    Raises
    ------
    ValueError
        If ``factor`` is given together with a literal ``popsize``: a
        factor scales the dimension-dependent default, so a fixed size
        and a factor contradict each other.
    """
    if factor is not None:
        if not callable(popsize):
            raise ValueError(
                f"popsize_factor={factor} scales the default population "
                f"size, so it cannot be combined with popsize={popsize}. "
                f"Set one of them."
            )
        return scale_popsize(
            int(popsize(count_parameters(model))),
            factor,
            even=popsize is variable_popsize_even,
        )
    if callable(popsize):
        return int(popsize(count_parameters(model)))
    return int(popsize)


def scale_popsize(default: int, factor: float, *, even: bool = False) -> int:
    """Scale a default population size by ``factor``, rounded down.

    The rule of the ``popsize_factor`` hyperparameter:
    ``max(2, floor(factor * default))``. A population needs two members
    for any EvoSax update, so a small factor never goes below 2. For an
    algorithm that requires an even population size (its default is
    :func:`variable_popsize_even`), the result is also rounded down to an
    even number, again at least 2.

    Parameters
    ----------
    default : int
        The default population size at the problem's dimensionality,
        for example ``variable_popsize(d)``.
    factor : float
        The multiple, greater than 0. ``1`` returns ``default``.
    even : bool, optional
        Round the result down to an even number. Defaults to ``False``.

    Returns
    -------
    int
        The scaled population size.

    Raises
    ------
    ValueError
        If ``factor`` is not greater than 0.
    """
    if not factor > 0:
        raise ValueError(f"popsize_factor must be > 0, got {factor}.")
    scaled = max(2, math.floor(factor * default))
    if even:
        scaled = max(2, scaled - scaled % 2)
    return scaled
