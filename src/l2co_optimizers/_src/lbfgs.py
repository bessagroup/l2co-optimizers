"""
The ``"lbfgs"`` registry entry: L-BFGS with a fresh PRNG key per
linesearch evaluation on stochastic tasks.

``optax.lbfgs`` freezes the extra keyword arguments of ``value_fn``
(including a PRNG key) for the whole inner zoom linesearch: the key is
extracted once in ``scale_by_zoom_linesearch.update_fn`` and bound
unchanged into the ``lax.while_loop`` body, so every trial evaluation
of one outer step sees the *same* noise realization. On top of that,
``optax.value_and_grad_from_state`` re-serves the value/gradient cached
at the end of the previous step's linesearch, which was computed under
the *previous* key — each outer step therefore straddles exactly two
realizations (see ``FEEDBACK_optax.md``).

For stochastic objectives whose randomness is driven by an explicit
key (the BBOB-noisy suite, mini-batched losses), the honest semantics
for benchmarking is one independent noise realization per function
evaluation — the same contract the evosax adapters implement by
splitting one key per population member. This module provides that,
keyed on the task:

* :func:`scale_by_zoom_linesearch_per_eval_key` — a drop-in for
  ``optax.scale_by_zoom_linesearch`` that carries a key through the
  linesearch ``while_loop`` and splits a fresh subkey for every inner
  evaluation.
* :func:`lbfgs_per_eval_key` — ``optax.lbfgs`` chained with that
  linesearch.
* :func:`lbfgs_update` — the registry factory behind
  ``optimizer="lbfgs"``. On stochastic tasks (``pass_rng`` true)
  it wires :func:`lbfgs_per_eval_key`; on deterministic tasks fresh
  keys are a mathematical no-op, so it uses the stock ``optax.lbfgs``
  wiring of ``optax_update_extra_kwargs`` (no key is ever
  handed to the loss function).

Per-evaluation keys make L-BFGS strictly *more* exposed to noise than
a per-step frozen realization (the zoom bracketing invariants then
compare values from different realizations), which is the point: the
optimizer is billed the same noise contract as every other optimizer
in the registry.

Two warm-start options serve a switch into L-BFGS (ADR 0015):

* :func:`scale_by_first_step` -- a stage between the direction and the
  line search with a per-coordinate first-step scale in its state, zero
  by default. :func:`write_first_step` sets it from a transfer bundle;
  the next step then searches along
  ``-sigma * (D * g) / rms(D * g)``, so its first trial has RMS length
  sigma, and the scale returns to zero.
* :func:`per_member` and ``popsize > 1`` -- ``m`` independent L-BFGS
  runs, one state and one line search per member, each member's trials
  billed.

Fevals are billed per linesearch trial, not per iteration
(``l2co ADR 0010``, superseding the flat ``1`` that ``l2co ADR 0006``
deferred): the count comes from
:func:`~l2co_optimizers._src.optax_implementations.step_fevals`, which reads
the linesearch's own ``num_linesearch_steps``. Both wirings below are
billed the same way, so deterministic and stochastic tasks stay
comparable.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

from typing import NamedTuple

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jax.tree_util import Partial
from jaxtyping import PRNGKeyArray, PyTree
from optax import OptState as OptaxState

# The (init_fn, step_fn, cond_fn) triple is not re-exported by optax's
# public namespace (only the assembled ``scale_by_zoom_linesearch``
# is) — see FEEDBACK_optax.md.
from optax._src.linesearch import zoom_linesearch

# Local
from l2co_optimizers._src.core.opt_history import OptHistory
from l2co_optimizers._src.core.state_transfer import (
    CONF_ABSENT,
    FAMILY_GRADIENT,
    TransferBundle,
    build_transfer_fns,
)
from l2co_optimizers._src.core.switch_ports import build_switch_ports
from l2co_optimizers._src.core.typing import (
    InitFunction,
    InputParameters,
    LossFunction,
    StepFunction,
    StopFunction,
)
from l2co_optimizers._src.core.update_class import UpdateClass
from l2co_optimizers._src.optax_implementations import (
    optax_update_extra_kwargs,
    step_fevals,
)
from l2co_optimizers._src.warm_transfer import build_warm_write_fn

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

DEFAULT_MAX_LINESEARCH_STEPS = 20
"""Linesearch trials allowed per outer step, matching ``optax.lbfgs``.

Also the per-iteration feval bound (plus one for the cache miss of
``optax.value_and_grad_from_state``) that :func:`lbfgs_update` reports
as ``UpdateClass.max_fevals_per_step``.
"""


def scale_by_zoom_linesearch_per_eval_key(
    max_linesearch_steps: int = DEFAULT_MAX_LINESEARCH_STEPS,
) -> optax.GradientTransformationExtraArgs:
    """Zoom linesearch drawing a fresh PRNG key per evaluation.

    Reuses optax's zoom machinery (``zoom_linesearch``'s
    ``init_fn``/``step_fn``/``cond_fn`` triple) but carries a key
    through the ``while_loop`` and splits one subkey per inner
    iteration, injected as the ``key`` keyword of ``value_fn``. Each
    trial evaluation of a stochastic objective therefore draws an
    independent noise realization, instead of the stock behavior
    where the whole linesearch shares the single realization bound at
    ``update`` time.

    The transformation state mirrors
    ``optax.ScaleByZoomLinesearchState`` (``learning_rate``,
    ``value``, ``grad``, ``info``), so
    ``optax.value_and_grad_from_state`` interoperates unchanged.

    Parameters
    ----------
    max_linesearch_steps : int, optional
        Maximum number of linesearch iterations (one evaluation
        each). Matches the default of the linesearch that
        ``optax.lbfgs`` ships with.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        Transformation whose ``update`` requires the extra keyword
        arguments ``value``, ``grad``, ``value_fn`` and ``key``;
        ``value_fn`` must accept a ``key`` keyword argument.
    """
    init_ls, step_ls, cond_step_ls = zoom_linesearch(
        max_linesearch_steps=max_linesearch_steps
    )

    def init_fn(params: PyTree) -> optax.ScaleByZoomLinesearchState:
        """Initialise the linesearch state (mirrors the stock init)."""
        placeholder = jnp.empty((), jax.tree.leaves(params)[0].dtype)
        val_dtype = jnp.real(placeholder).dtype
        return optax.ScaleByZoomLinesearchState(
            learning_rate=jnp.asarray(1.0, dtype=val_dtype),
            value=jnp.asarray(jnp.inf, dtype=val_dtype),
            grad=optax.tree.zeros_like(params),
            info=optax.ZoomLinesearchInfo(
                num_linesearch_steps=jnp.asarray(0),
                decrease_error=jnp.asarray(jnp.inf),
                curvature_error=jnp.asarray(jnp.inf),
            ),
        )

    def update_fn(
        updates: PyTree,
        state: optax.ScaleByZoomLinesearchState,
        params: PyTree,
        *,
        value: jax.Array,
        grad: PyTree,
        value_fn: LossFunction,
        key: PRNGKeyArray,
        **extra_args,
    ) -> tuple[PyTree, optax.ScaleByZoomLinesearchState]:
        """Scale ``updates`` by a stepsize found under per-eval keys.

        ``value`` and ``grad`` seed the Wolfe reference
        (``value_init`` / ``slope_init``); when they come from
        ``optax.value_and_grad_from_state`` they belong to the
        realization of the *previous* step's key — a property of the
        caching utility, not of this linesearch.
        """
        del extra_args
        value_and_grad_fn = jax.value_and_grad(value_fn)

        init_state = init_ls(
            updates,
            params,
            value=value,
            grad=grad,
            prev_stepsize=state.learning_rate,
            initial_guess_strategy="one",
        )

        def cond_fn(carry) -> jax.Array:
            _, ls_state = carry
            return cond_step_ls(ls_state)

        def body_fn(carry):
            loop_key, ls_state = carry
            loop_key, eval_key = jr.split(loop_key)
            ls_state = step_ls(
                ls_state,
                value_and_grad_fn=value_and_grad_fn,
                fn_kwargs={"key": eval_key},
            )
            return (loop_key, ls_state)

        _, final = jax.lax.while_loop(cond_fn, body_fn, (key, init_state))

        learning_rate = final.stepsize
        scaled_updates = optax.tree.scale(learning_rate, updates)
        new_state = optax.ScaleByZoomLinesearchState(
            learning_rate=learning_rate,
            value=final.value,
            grad=final.grad,
            info=optax.ZoomLinesearchInfo(
                num_linesearch_steps=final.count,
                decrease_error=final.decrease_error,
                curvature_error=final.curvature_error,
            ),
        )
        return scaled_updates, optax.tree.cast_like(
            new_state, other_tree=state
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


class FirstStepState(NamedTuple):
    """State of :func:`scale_by_first_step`.

    Attributes
    ----------
    first_step_scale : PyTree
        Per-coordinate first-step scale ``sigma * D``, shaped like the
        parameters. All zeros (the default, and after the step that used
        it) leaves the direction unchanged.
    """

    first_step_scale: PyTree


def _tree_rms(tree: PyTree) -> jax.Array:
    """Root-mean-square over every element of every leaf of ``tree``."""
    leaves = jax.tree.leaves(tree)
    total = sum(jnp.sum(jnp.square(leaf)) for leaf in leaves)
    count = sum(jnp.size(leaf) for leaf in leaves)
    return jnp.sqrt(total / count)


def scale_by_first_step() -> optax.GradientTransformationExtraArgs:
    """Replace one step's direction with a scaled, shaped gradient step.

    Sits between L-BFGS's direction and its line search. Its state holds
    a per-coordinate scale ``s = sigma * D``, with ``D`` of RMS 1 (all
    ones for a plain scale), so ``sigma = rms(s)``. While ``s`` is zero,
    the default, it passes the direction through unchanged. When ``s``
    holds a finite, non-zero value, the next update returns

    ``-sigma * (D * g) / rms(D * g) = -rms(s) * (s * g) / rms(s * g)``

    and clears ``s``. With the line search's ``"one"`` initial guess the
    first trial step therefore has RMS length sigma (ADR 0015).

    ``g`` is the ``grad`` extra argument when one is passed, which every
    caller in the L2CO ecosystem does; otherwise the negated incoming
    direction, which is a multiple of the gradient on the first step
    after a reset, when the L-BFGS memory is empty.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        The stage. Its ``update`` accepts and ignores every other extra
        argument.
    """

    def init_fn(params: PyTree) -> FirstStepState:
        return FirstStepState(first_step_scale=optax.tree.zeros_like(params))

    def update_fn(updates, state, params=None, *, grad=None, **extra_args):
        del params, extra_args
        scale = state.first_step_scale
        if grad is None:
            grad = optax.tree.scale(-1.0, updates)
        shaped = jax.tree.map(lambda s, g: s * g, scale, grad)
        sigma = _tree_rms(scale)
        norm = _tree_rms(shaped)
        active = (sigma > 0) & jnp.isfinite(sigma) & (norm > 0)
        active = active & jnp.isfinite(norm)
        factor = jnp.where(active, sigma / jnp.where(active, norm, 1.0), 0.0)
        new_updates = jax.tree.map(
            lambda u, d: jnp.where(active, (-factor * d).astype(u.dtype), u),
            updates,
            shaped,
        )
        return new_updates, FirstStepState(
            first_step_scale=optax.tree.zeros_like(scale)
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def write_first_step(
    bundle: TransferBundle, opt_state: PyTree, *, shaped: bool = False
) -> PyTree:
    """Set the next L-BFGS step to a first trial of RMS length sigma.

    The write behind the ``sigma_step`` and ``diag_step`` warm starts
    (l2co ADR 0030, ADR 0015). Call it after the reset, because a reset
    clears the scale. It writes ``bundle.sigma``, times
    ``bundle.diag_scale`` when ``shaped``, into every
    :class:`FirstStepState` of ``opt_state``; a per-member state gets the
    same scale for every member. When the bundle carries no usable
    scale (``conf_sigma`` absent, or ``sigma`` not finite and positive),
    it writes zero, which leaves the next step as it is.

    Parameters
    ----------
    bundle : TransferBundle
        The outgoing optimizer's bundle.
    opt_state : PyTree
        An L-BFGS state from :func:`stock_lbfgs`,
        :func:`lbfgs_per_eval_key` or :func:`per_member`.
    shaped : bool, optional
        ``True`` for ``diag_step``: shape the step by
        ``bundle.diag_scale``. ``False`` (default) for ``sigma_step``.

    Returns
    -------
    PyTree
        ``opt_state`` with the scale written.

    Raises
    ------
    ValueError
        If ``opt_state`` has no first-step scale.
    """
    current = optax.tree.get(opt_state, "first_step_scale")
    if current is None:
        raise ValueError(
            "opt_state has no first_step_scale: it is not an L-BFGS state "
            "from l2co_optimizers (ADR 0015)"
        )
    sigma = jnp.asarray(bundle.sigma, dtype=float)
    usable = (
        (bundle.conf_sigma > CONF_ABSENT) & jnp.isfinite(sigma) & (sigma > 0)
    )
    sigma = jnp.where(usable, sigma, 0.0)
    if shaped:
        target = jax.tree.map(lambda d: sigma * d, bundle.diag_scale)
    else:
        target = jax.tree.map(
            lambda c: jnp.full(jnp.shape(c), sigma), bundle.x
        )
    new = jax.tree.map(
        lambda c, t: jnp.broadcast_to(
            jnp.asarray(t, dtype=c.dtype), jnp.shape(c)
        ),
        current,
        target,
    )
    return optax.tree.set(opt_state, first_step_scale=new)


def _lbfgs_chain(
    learning_rate: float | None,
    memory_size: int,
    scale_init_precond: bool,
    linesearch: optax.GradientTransformationExtraArgs,
) -> optax.GradientTransformationExtraArgs:
    """``optax.lbfgs`` with :func:`scale_by_first_step` before the search.

    The same chain as ``optax.lbfgs`` (``optax/_src/alias.py``), plus the
    first-step stage, which is the identity while its scale is zero.
    """
    if learning_rate is None:
        base_scaling = optax.scale(-1.0)
    else:
        base_scaling = optax.scale_by_learning_rate(learning_rate)
    return optax.chain(
        optax.scale_by_lbfgs(
            memory_size=memory_size, scale_init_precond=scale_init_precond
        ),
        base_scaling,
        scale_by_first_step(),
        linesearch,
    )


def per_member(
    transform: optax.GradientTransformationExtraArgs,
) -> optax.GradientTransformationExtraArgs:
    """Run ``transform`` once per member: one state and one line search.

    ``params``, ``updates``, ``value`` and ``grad`` carry a leading
    member axis ``m``; ``init`` and ``update`` are vmapped over it, and
    every other extra argument (``value_fn``) is shared, called on one
    member's parameters. Used for L-BFGS with ``popsize > 1``, the
    ``top_m`` warm start (l2co ADR 0030, ADR 0015): members never share
    curvature, step or line search. Under ``vmap`` a line search that
    finishes early stops changing while the others run, so its own
    ``num_linesearch_steps`` stays its own count of trials, and
    :func:`~l2co_optimizers._src.optax_implementations.step_fevals` sums
    them.

    Parameters
    ----------
    transform : optax.GradientTransformationExtraArgs
        A single-member transform, such as :func:`stock_lbfgs`.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        The per-member transform.
    """

    def init_fn(params: PyTree) -> PyTree:
        return jax.vmap(transform.init)(params)

    def update_fn(
        updates, state, params=None, *, value=None, grad=None, **extra_args
    ):
        def one(u, s, p, v, g):
            kwargs = dict(extra_args)
            if v is not None:
                kwargs["value"] = v
            if g is not None:
                kwargs["grad"] = g
            return transform.update(u, s, p, **kwargs)

        return jax.vmap(one)(updates, state, params, value, grad)

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def lbfgs_per_eval_key(
    learning_rate: float | None = None,
    memory_size: int = 10,
    scale_init_precond: bool = True,
    max_linesearch_steps: int = DEFAULT_MAX_LINESEARCH_STEPS,
) -> optax.GradientTransformationExtraArgs:
    """``optax.lbfgs`` with the per-eval-key zoom linesearch.

    Parameters
    ----------
    learning_rate : float or None, optional
        Global scaling factor; ``None`` (default) leaves the stepsize
        to the linesearch, matching ``optax.lbfgs``.
    memory_size : int, optional
        Number of past parameter/gradient differences kept to
        approximate the inverse Hessian.
    scale_init_precond : bool, optional
        Whether to scale the identity preconditioner seed.
    max_linesearch_steps : int, optional
        Maximum number of linesearch iterations per outer step.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        The optimizer; its ``update`` requires ``value``, ``grad``,
        ``value_fn`` and ``key`` extra keyword arguments.
    """
    return _lbfgs_chain(
        learning_rate,
        memory_size,
        scale_init_precond,
        scale_by_zoom_linesearch_per_eval_key(
            max_linesearch_steps=max_linesearch_steps
        ),
    )


def stock_lbfgs(
    learning_rate: float | None = None,
    memory_size: int = 10,
    scale_init_precond: bool = True,
    max_linesearch_steps: int = DEFAULT_MAX_LINESEARCH_STEPS,
) -> optax.GradientTransformationExtraArgs:
    """``optax.lbfgs`` accepting the same signature as the per-eval
    variant.

    Used by :func:`lbfgs_update` as the deterministic-task fallback,
    and by ``l2co_optimizers._src.optimizer_parts.l2co_native_optax`` as
    the *only* L-BFGS variant on the parts path (l2co's ``SubOpt``) —
    that path has no channel for a per-evaluation key (see
    :func:`~l2co_optimizers._src.optimizer_parts.optimizer_parts`).
    """
    return _lbfgs_chain(
        learning_rate,
        memory_size,
        scale_init_precond,
        optax.scale_by_zoom_linesearch(
            max_linesearch_steps=max_linesearch_steps,
            initial_guess_strategy="one",
        ),
    )


def optax_per_eval_key_fn(
    static: PyTree,
    optimizer: optax.GradientTransformationExtraArgs,
    loss_fn: LossFunction,
    bounded: tuple[float | None, float | None] | None,
    opt_hash: int,
    **kwargs,
) -> tuple[InitFunction, StepFunction]:
    """
    Creates initialization and step functions threading a PRNG key
    through the optimizer's ``update`` instead of freezing it into
    ``value_fn``.

    The counterpart of ``optax_extra_kwargs_fn`` for optimizers built
    around :func:`scale_by_zoom_linesearch_per_eval_key`: the loss
    closure is built *without* a key
    (``Partial(loss_fn, **sample)``) and the step's key is passed as
    the ``key`` extra argument of ``optimizer.update``, where the
    linesearch splits it per evaluation. The same key seeds the
    recompute branch of ``optax.value_and_grad_from_state`` (only
    taken at the first step or after a non-finite cached value).

    Only meaningful for stochastic losses; the caller must guarantee
    ``loss_fn`` accepts a ``key`` keyword argument (``pass_rng``
    true).

    Parameters
    ----------
    static : PyTree
        Static model parameters.
    optimizer : optax.GradientTransformationExtraArgs
        Optimizer whose ``update`` consumes ``value``, ``grad``,
        ``value_fn`` and ``key`` (e.g. :func:`lbfgs_per_eval_key`).
    loss_fn : LossFunction
        Loss function to optimize; must accept ``key``.
    bounded : tuple[float | None, float | None] or None
        Parameter bounds for clipping. ``None``, or ``None`` on one
        side, leaves that side unbounded.
    opt_hash : int
        Hash for optimizer step tracking.
    **kwargs
        Additional arguments.

    Returns
    -------
    tuple[InitFunction, StepFunction]
        Initialization and step functions for optimization.
    """
    if bounded is None:
        bounded = (None, None)

    def init_fn(
        params: InputParameters, key: PRNGKeyArray = None, **sample
    ) -> OptaxState:
        """Initialise the per-eval-key Optax optimizer state."""
        params = jax.tree.map(lambda x: x[0], params)
        opt_state = optimizer.init(params)
        return opt_state

    def step_fn(
        carry: tuple[InputParameters, OptaxState, PRNGKeyArray],
        sample: dict,
    ) -> tuple[tuple[InputParameters, OptaxState, PRNGKeyArray], OptHistory]:
        """Perform one L-BFGS step under per-evaluation noise keys."""
        input_params, opt_state, key = carry
        new_key, eval_key = jr.split(key)

        input_params = jax.tree.map(
            lambda x: jnp.squeeze(x, axis=0), input_params
        )

        model = eqx.combine(input_params, static)
        fn = Partial(loss_fn, **sample)

        loss, grads = optax.value_and_grad_from_state(fn)(
            model, state=opt_state, key=eval_key
        )

        updates, new_opt_state = optimizer.update(
            grads,
            opt_state,
            input_params,
            value=loss,
            grad=grads,
            value_fn=fn,
            key=eval_key,
        )

        new_params = eqx.apply_updates(input_params, updates)

        history = OptHistory(
            loss=jax.tree.map(lambda x: jnp.expand_dims(x, 0), loss),
            params=jax.tree.map(lambda x: jnp.expand_dims(x, 0), input_params),
            grads=jax.tree.map(lambda x: jnp.expand_dims(x, 0), grads),
            update_step=jnp.array(opt_hash, dtype=int),
            fevals=step_fevals(opt_state, new_opt_state),
            iterations=jnp.array(1, dtype=int),
        )

        new_params = jax.tree.map(lambda p: jnp.clip(p, *bounded), new_params)

        # Expand dimensions
        new_params = jax.tree.map(lambda x: jnp.expand_dims(x, 0), new_params)

        return (new_params, new_opt_state, new_key), history

    return init_fn, step_fn


def lbfgs_per_member_fn(
    static: PyTree,
    optimizer: optax.GradientTransformationExtraArgs,
    loss_fn: LossFunction,
    bounded: tuple[float | None, float | None] | None,
    opt_hash: int,
    pass_rng: bool,
    popsize: int,
) -> tuple[InitFunction, StepFunction]:
    """Init and step functions for ``popsize`` independent L-BFGS runs.

    The registry counterpart of :func:`per_member` (ADR 0015): one
    optimizer state per member, and each step is the single-member step
    of :func:`optax_per_eval_key_fn` (``pass_rng``) or of
    ``optax_extra_kwargs_fn`` (otherwise), vmapped over the members. On a
    stochastic task every member gets its own key. The step bills the
    sum of the members' trials.

    Parameters
    ----------
    static : PyTree
        Static model parameters.
    optimizer : optax.GradientTransformationExtraArgs
        A single-member L-BFGS: :func:`lbfgs_per_eval_key` when
        ``pass_rng``, :func:`stock_lbfgs` otherwise.
    loss_fn : LossFunction
        Loss function to optimize.
    bounded : tuple[float | None, float | None] or None
        Parameter bounds for clipping.
    opt_hash : int
        Hash for optimizer step tracking.
    pass_rng : bool
        Whether ``loss_fn`` takes a ``key``; also selects the
        ``update`` signature of ``optimizer``.
    popsize : int
        Number of members ``m``.

    Returns
    -------
    tuple[InitFunction, StepFunction]
        ``init_fn(params)`` takes ``params`` with a leading axis of
        ``m``; ``step_fn`` records ``m`` losses per step.
    """
    if bounded is None:
        bounded = (None, None)

    def init_fn(
        params: InputParameters, key: PRNGKeyArray = None, **sample
    ) -> OptaxState:
        """One L-BFGS state per member."""
        return jax.vmap(optimizer.init)(params)

    def step_fn(
        carry: tuple[InputParameters, OptaxState, PRNGKeyArray],
        sample: dict,
    ) -> tuple[tuple[InputParameters, OptaxState, PRNGKeyArray], OptHistory]:
        """One L-BFGS step of every member."""
        input_params, opt_state, key = carry
        new_key, eval_key = jr.split(key)
        member_keys = jr.split(eval_key, popsize)

        def member(params, state, member_key):
            model = eqx.combine(params, static)
            fn = Partial(loss_fn, **sample)
            if pass_rng:
                loss, grads = optax.value_and_grad_from_state(fn)(
                    model, state=state, key=member_key
                )
                updates, new_state = optimizer.update(
                    grads,
                    state,
                    params,
                    value=loss,
                    grad=grads,
                    value_fn=fn,
                    key=member_key,
                )
            else:
                loss, grads = optax.value_and_grad_from_state(fn)(
                    model, state=state
                )
                updates, new_state = optimizer.update(
                    grads,
                    state,
                    params,
                    value=loss,
                    grad=grads,
                    value_fn=fn,
                )
            new_params = eqx.apply_updates(params, updates)
            new_params = jax.tree.map(
                lambda p: jnp.clip(p, *bounded), new_params
            )
            return (
                new_params,
                new_state,
                loss,
                grads,
                step_fevals(state, new_state),
            )

        new_params, new_opt_state, loss, grads, fevals = jax.vmap(member)(
            input_params, opt_state, member_keys
        )

        history = OptHistory(
            loss=loss,
            params=input_params,
            grads=grads,
            update_step=jnp.array(opt_hash, dtype=int),
            fevals=jnp.sum(fevals),
            iterations=jnp.array(1, dtype=int),
        )
        return (new_params, new_opt_state, new_key), history

    return init_fn, step_fn


def lbfgs_update(
    *,
    model: PyTree,
    loss_fn: LossFunction,
    pass_rng: bool,
    opt_hash: int,
    popsize: int = 1,
    bounded: tuple[float | None, float | None] | None = (None, None),
    stop_fn: StopFunction | None = None,
    **hyperparameters,
) -> UpdateClass:
    """Construct the ``UpdateClass`` behind ``optimizer="lbfgs"``.

    On stochastic tasks (``pass_rng`` true) the optimizer is
    :func:`lbfgs_per_eval_key`, driven by
    :func:`optax_per_eval_key_fn` so every linesearch evaluation
    draws an independent noise realization. On deterministic tasks
    fresh keys per evaluation are a mathematical no-op, so the
    factory delegates to ``optax_update_extra_kwargs``
    with a stock ``optax.lbfgs`` of the same configuration — no key
    is ever passed to the loss function, and trajectories are
    identical to the previous ``optax_implementations`` wiring of
    ``"lbfgs"``.

    Parameters
    ----------
    model : PyTree
        Model whose inexact-array leaves are optimized; the rest is
        recombined as static structure.
    loss_fn : LossFunction
        ``loss_fn(model, **sample)`` -- or ``loss_fn(model, key=key,
        **sample)`` when ``pass_rng`` -- returning a scalar loss.
    pass_rng : bool
        Whether ``loss_fn`` takes a ``key`` keyword (a stochastic loss).
    opt_hash : int
        Stable hash stamped into ``OptHistory.update_step``.
    popsize : int, optional
        Number of independent L-BFGS runs; defaults to 1. With
        ``popsize`` ``m > 1`` every member has its own state and line
        search (:func:`lbfgs_per_member_fn`, ADR 0015), and a step bills
        all ``m`` line searches.
    bounded : tuple[float | None, float | None] or None, optional
        Box bounds applied to parameters after each step. Defaults to
        ``(None, None)``; ``None``, or ``None`` on one side, leaves that
        side unbounded.
    stop_fn : StopFunction or None, optional
        Stopping function.
    **hyperparameters
        Forwarded to :func:`lbfgs_per_eval_key` (``learning_rate``,
        ``memory_size``, ``scale_init_precond``,
        ``max_linesearch_steps``).

    Returns
    -------
    UpdateClass
        Configured optimizer wrapper.
    """
    if bounded is None:
        bounded = (None, None)

    # One evaluation per linesearch trial, plus the cache miss of
    # ``optax.value_and_grad_from_state`` on the first step, per member.
    max_fevals_per_step = popsize * (
        hyperparameters.get(
            "max_linesearch_steps", DEFAULT_MAX_LINESEARCH_STEPS
        )
        + 1
    )
    # L-BFGS's last accepted step is recoverable from
    # ``diff_params_memory``, but nothing a switch carries survives its
    # ``init`` -- so it is a scale *provider* and not a receiver. Both
    # halves come from the ``"lbfgs"`` entry in ``TRANSFER_OVERRIDES``.
    # The warm-start first step is written separately, with
    # :func:`write_first_step` (ADR 0015).
    read_fn, write_fn = build_transfer_fns(
        "lbfgs", FAMILY_GRADIENT, hyperparameters
    )
    warm_write_fn = build_warm_write_fn(
        "lbfgs", FAMILY_GRADIENT, hyperparameters
    )
    switch_ports = build_switch_ports("lbfgs", FAMILY_GRADIENT)

    if popsize > 1:
        _, static = eqx.partition(model, eqx.is_inexact_array)
        init_fn, step_fn = lbfgs_per_member_fn(
            static=static,
            optimizer=(
                lbfgs_per_eval_key(**hyperparameters)
                if pass_rng
                else stock_lbfgs(**hyperparameters)
            ),
            loss_fn=loss_fn,
            bounded=bounded,
            opt_hash=opt_hash,
            pass_rng=pass_rng,
            popsize=popsize,
        )
        return UpdateClass(
            init_fn=init_fn,
            step_fn=step_fn,
            popsize=popsize,
            hash=opt_hash,
            stop_fn=stop_fn,
            max_fevals_per_step=max_fevals_per_step,
            family=FAMILY_GRADIENT,
            transfer_read_fn=read_fn,
            transfer_write_fn=write_fn,
            warm_write_fn=warm_write_fn,
            switch_ports=switch_ports,
        )

    if not pass_rng:
        # ``name`` is load-bearing, not decorative: it is what resolves
        # the ``"lbfgs"`` entry in ``TRANSFER_OVERRIDES``. Omitting it
        # falls back to the ``gradient`` family default, whose reader
        # looks for a momentum field L-BFGS does not have and therefore
        # reports ``CONF_ABSENT`` -- so this path would silently carry no
        # scale at all on every deterministic task, which is most of
        # them.
        return optax_update_extra_kwargs(
            model=model,
            loss_fn=loss_fn,
            pass_rng=pass_rng,
            optimizer=stock_lbfgs,
            opt_hash=opt_hash,
            popsize=popsize,
            bounded=bounded,
            stop_fn=stop_fn,
            max_fevals_per_step=max_fevals_per_step,
            name="lbfgs",
            **hyperparameters,
        )

    _, static = eqx.partition(model, eqx.is_inexact_array)

    init_fn, step_fn = optax_per_eval_key_fn(
        static=static,
        optimizer=lbfgs_per_eval_key(**hyperparameters),
        loss_fn=loss_fn,
        bounded=bounded,
        opt_hash=opt_hash,
    )

    return UpdateClass(
        init_fn=init_fn,
        step_fn=step_fn,
        popsize=popsize,
        hash=opt_hash,
        stop_fn=stop_fn,
        max_fevals_per_step=max_fevals_per_step,
        family=FAMILY_GRADIENT,
        transfer_read_fn=read_fn,
        transfer_write_fn=write_fn,
        warm_write_fn=warm_write_fn,
        switch_ports=switch_ports,
    )


lbfgs_mapping = {"lbfgs": Partial(lbfgs_update)}
