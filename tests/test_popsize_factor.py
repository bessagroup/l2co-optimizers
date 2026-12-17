"""The ``popsize_factor`` hyperparameter of the EvoSax factories.

An explicit ``popsize`` fixes the population size for every problem. A
``popsize_factor`` scales the dimension-dependent default instead, so one
``OptimizationStep`` gives, for example, twice the default at every
dimensionality: ``max(2, floor(factor * default))``, rounded down to an
even number for the algorithms that need one.
"""

#                                                                       Modules
# =============================================================================

# Third-party
import jax.numpy as jnp
import pytest

# Local
from l2co_optimizers import OptimizationStep, optimizer_mapping
from l2co_optimizers._src.core.popsize import (
    resolve_popsize,
    scale_popsize,
    variable_popsize,
    variable_popsize_even,
)
from l2co_optimizers._src.optimizer_parts import (
    resolve_popsize as resolve_step_popsize,
)

from .toy_problems import run_steps, sphere_problem

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

FACTORS = [0.5, 1, 2, 4, 8, 16]

#: CMA-ES population size per factor at d = 2, 16 and 1024, where the
#: default ``int(4 + 3 ln d)`` is 6, 12 and 24.
EXPECTED = {
    2: [3, 6, 12, 24, 48, 96],
    16: [6, 12, 24, 48, 96, 192],
    1024: [12, 24, 48, 96, 192, 384],
}


def _step_popsize(name: str, dim: int, **hyperparameters) -> int:
    step = OptimizationStep(optimizer=name, hyperparameters=hyperparameters)
    return resolve_step_popsize(step, **sphere_problem(dim))


#                                                                    The rule
# =============================================================================


def test_factor_one_returns_the_default():
    assert scale_popsize(7, 1) == 7


@pytest.mark.parametrize(
    ("default", "factor", "expected"),
    [(6, 0.5, 3), (7, 0.5, 3), (4, 0.25, 2), (4, 0.1, 2), (6, 2.5, 15)],
)
def test_scaled_size_is_rounded_down_and_at_least_two(
    default, factor, expected
):
    assert scale_popsize(default, factor) == expected


@pytest.mark.parametrize(
    ("default", "factor", "expected"),
    [(8, 0.5, 4), (6, 0.5, 2), (10, 0.5, 4), (4, 0.25, 2), (8, 1.5, 12)],
)
def test_even_scaled_size_is_rounded_down_to_even(default, factor, expected):
    assert scale_popsize(default, factor, even=True) == expected


@pytest.mark.parametrize("factor", [0, -1])
def test_factor_must_be_positive(factor):
    with pytest.raises(ValueError, match="must be > 0"):
        scale_popsize(6, factor)


def test_factor_and_fixed_popsize_are_refused():
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_popsize(16, jnp.zeros(4), factor=2)


def test_no_factor_keeps_the_old_resolution():
    model = jnp.zeros(16)
    assert resolve_popsize(variable_popsize, model) == 12
    assert resolve_popsize(10, model) == 10


#                                                   Through the optimizer step
# =============================================================================


@pytest.mark.parametrize("dim", sorted(EXPECTED))
def test_cmaes_population_follows_the_dimension(dim):
    sizes = [_step_popsize("cmaes", dim, popsize_factor=f) for f in FACTORS]
    assert sizes == EXPECTED[dim]
    # The 1x size is the default an entry without popsize_factor gets.
    assert _step_popsize("cmaes", dim) == EXPECTED[dim][1]


def test_cmaes_refuses_factor_with_fixed_popsize():
    with pytest.raises(ValueError, match="cannot be combined"):
        _step_popsize("cmaes", 4, popsize=8, popsize_factor=2)


def test_even_required_algorithm_stays_even():
    # d = 3: the even default is 8, so 0.75x is 6 and 0.6x is 4 (4.8).
    assert variable_popsize_even(3) == 8
    assert _step_popsize("openes", 3, popsize_factor=0.75) == 6
    assert _step_popsize("openes", 3, popsize_factor=0.6) == 4


def test_population_based_algorithm_takes_the_factor():
    assert _step_popsize("pso", 16, popsize_factor=2) == 24


def test_factor_is_part_of_the_schedule_name():
    step = OptimizationStep(
        optimizer="cmaes",
        hyperparameters={"std_init": 0.2, "popsize_factor": 2},
    )
    assert step.name == "cmaes_std_init=0.2_popsize_factor=2"


@pytest.mark.parametrize("factor", [0.5, 4])
def test_scaled_cmaes_runs(factor):
    problem = sphere_problem(4)
    update_class = optimizer_mapping("cmaes")(
        **problem,
        opt_hash=0,
        std_init=0.2,
        popsize_factor=factor,
    )
    assert update_class.popsize == scale_popsize(variable_popsize(4), factor)
    params, _, histories = run_steps(update_class, problem["model"], 5)
    assert params.shape == (update_class.popsize, 4)
    assert bool(jnp.all(jnp.isfinite(params)))
