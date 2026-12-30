# API Reference

The whole public surface is the flat `l2co_optimizers` namespace. It holds what the sibling packages use, plus what an author of a new bare optimizer needs (the registry, `UpdateClass` and its contract types, the loss helpers, state transfer); the per-library factories and tables behind the registry are private. It is organised here the way an optimizer author meets it: the registry and the container every factory returns, the loop that runs it, the spec that names an optimizer, the contract types, then the strategy-facing layer meta-optimizers dispatch through. The built-in optimizers are reached by registry name (`optimizer_mapping("shade")`), not by class.

## Registry & construction

::: l2co_optimizers.optimizer_mapping

::: l2co_optimizers.register_optimizer

### Constraint handling

Each registry entry declares how far it can enforce constraints: `CONSTRAINTS_NONE` (`"none"`, candidates are only clipped to `bounded`), `CONSTRAINTS_BOX` (`"box"`, the optimizer keeps its own state inside the box) or `CONSTRAINTS_GENERAL` (`"general"`, the solver also takes inequality and equality constraints, which nothing passes it yet). `CONSTRAINT_HANDLING_LEVELS` lists them weakest first. `register_optimizer` takes the level as `constraint_handling=` ([ADR 0008](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0008-constraint-handling-per-registry-entry.md)).

::: l2co_optimizers.constraint_handling

::: l2co_optimizers.UpdateClass

::: l2co_optimizers.create_schedules_experimentdata

### Per-library registries

`optimizers` is the merge of one name -> factory dict per library. The ones l2co groups its plot categories by are exported on their own: `optax_mapping`, `normalized_evosax` (the normalized-name -> evosax class table), `normalized_optax_normal`, `lbfgs_mapping`, `shade_mapping`, `turbo_mapping` and `rbf_trust_region_mapping`. The optimistix minimisers (`bfgs`, `dfp`, `nonlinearcg`, `neldermead`) are reached by name only; their mapping stays private. They are plain-run entries: `optimizer_parts` refuses them, so they cannot sit in a switching menu ([ADR 0001](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0001-optimistix-minimisers-as-plain-run-entries.md)). The scipy minimisers (`cobyqa`, `cobyla`, `powell`, `tnc`, `trustkrylov`) are the same: reached by name only, with a private mapping, and refused by `optimizer_parts`. They run their whole budget in one host callback, and `cobyqa`, `cobyla` and `powell` hold the `FAMILY_DERIVATIVE_FREE` family ([ADR 0002](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0002-scipy-minimisers-as-whole-run-callback-entries.md)). The differential-evolution variants `jde21` and `jde21_metabox` are reached by name only too; their mapping and classes stay private, and they need the `max_fevals` hyperparameter and a box to run. scipy's `lbfgsb` and `slsqp` are reached by name only too, but they are stepped one evaluation at a time, so `optimizer_parts` unpacks them into `GradientParts` ([ADR 0011](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0011-plain-run-entries-that-can-be-stepped-join-switching-menus.md)). `trustconstr` and `ipopt` are reached by name only as well; without a box each runs as a JAX port of its solver, which `optimizer_parts` unpacks into `GradientParts` too ([ADR 0013](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0013-trust-constr-as-a-jax-port.md), [ADR 0014](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0014-ipopt-as-a-jax-port.md)).

## Running an optimizer

The run loop is a set of [`UpdateClass`](#l2co_optimizers.UpdateClass) methods (`init_state`, `step`, `run`, `batch_run`, `batch_run_fused`, `batch_run_sequential`; l2co ADR 0017). It takes a plain `dict[str, Array]` dataset and threads these states. Exporting a `HistoryState` to xarray or to a `DataLoader` is l2co's job (`l2co.history_to_xarray` and friends).

::: l2co_optimizers.BatchState

::: l2co_optimizers.HistoryState

### Run state

`RunState` bundles one optimizer's population, running best, optimizer state and `UpdateClass`. `RunState.init` builds it from an already-built `UpdateClass`, a `model`, a `dataset` and a `batch_size`; `reset` / `batch_reset` sample a fresh population, and `run` / `batch_evaluate` hand the state to the methods above. Resolving an `OptimizationStep` against a task is l2co's `init_run_state`.

::: l2co_optimizers.RunState

::: l2co_optimizers.reset

::: l2co_optimizers.run

::: l2co_optimizers.batch_evaluate

::: l2co_optimizers.evaluate

`Carry` is the scan carry, `(params, opt_state, key, batch_state, done, recent_history)`. `RunResult` is what every run driver returns, `(params, best_params, best_loss, opt_state, batch_state, history_state)`.

## Optimizer specification

::: l2co_optimizers.OptimizationStep

::: l2co_optimizers.register_schedule_namer

## Contract types

::: l2co_optimizers.OptHistory

::: l2co_optimizers.RecentHistory

## Loss evaluation

::: l2co_optimizers.vmapped_loss

::: l2co_optimizers.vmapped_loss_and_grad

::: l2co_optimizers.vmapped_loss_with_rng

::: l2co_optimizers.vmapped_loss_and_grad_with_rng

## Samplers

::: l2co_optimizers.get_sampler

::: l2co_optimizers.random_sampling

::: l2co_optimizers.normal_sampling

::: l2co_optimizers.xavier_sampling

::: l2co_optimizers.constant_sampling

::: l2co_optimizers.grid_sampling

## Population sizes

::: l2co_optimizers.count_parameters

::: l2co_optimizers.shade_popsize

## Built-in algorithms

::: l2co_optimizers.shade_update

::: l2co_optimizers.nl_shade_rsp_update

::: l2co_optimizers.nl_shade_rsp_metabox_update

## Optimizer parts

What a loop that switches between optimizers drives directly. The
switching layer itself (`SubOpt`, the handshake policy, menu
evaluation) lives in l2co (l2co ADR 0019).

::: l2co_optimizers.optimizer_parts

::: l2co_optimizers.GradientParts

::: l2co_optimizers.PopulationParts

::: l2co_optimizers.step_fevals

## Warm-start hooks

Per-optimizer hooks for a caller that hands curvature from `cmaes` to `bfgs` and back (the CMA-ES -> BFGS warm starts of trajectory-based selection and best single switch; issue #64). They act on one optimizer's state, between `init_fn` and the first step, and are not part of the `TransferBundle`, which carries scale only (ADR 0013). Matrices are in the raveled coordinates of the parameters. The hooks take any matrix: whether BFGS gets `C` or `sigma**2 * C` is the caller's choice (see `seed_inverse_hessian`).

::: l2co_optimizers.seed_inverse_hessian

::: l2co_optimizers.read_inverse_hessian

::: l2co_optimizers.read_cmaes

::: l2co_optimizers.seed_cmaes_covariance

### Warm starts for a switch into L-BFGS

The optimizer half of l2co ADR 0030's warm-start variants ([ADR 0015](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0015-warm-start-parts-for-a-switch-into-lbfgs.md)). A warm-start reader fills the bundle's `mean` and `diag_scale`. `write_first_step` sets the next L-BFGS step after a reset. `lbfgs` with `popsize` `m > 1` runs `m` independent L-BFGS runs, on both construction paths.

::: l2co_optimizers.build_warm_start_reader

::: l2co_optimizers.read_warm_start_absent

::: l2co_optimizers.write_first_step

## State transfer

::: l2co_optimizers.TransferBundle

::: l2co_optimizers.build_transfer_fns

### The `warm` transfer state

The optimizer half of the `warm` transfer state ([ADR 0016](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0016-the-warm-transfer-state.md)). Its `x` is the last point of the outgoing optimizer, with its loss and gradient. A distribution optimizer that takes over from another one starts at the mean of the sender instead. The bundle also carries an archive of evaluated points and the last secant pair. Every switchable optimizer has a `warm_write_fn` on both construction paths. It sanitizes the bundle, clamps sigma around the receiver's init scale, and then writes. `full` is unchanged. The quasi-Newton receivers build step pairs from the archive's gradients, and the mutation GAs take its rows as parents ([ADR 0017](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0017-warm-writers-read-the-archive.md)). The bundle also carries a `Shape`: which directions of the sender's search are wide and which are narrow. The evolution strategies with a covariance or a width per coordinate, `bfgs`, `dfp` and `rprop` take it, at an unchanged width ([ADR 0018](https://github.com/bessagroup/l2co-optimizers/blob/develop/docs/adr/0018-the-warm-transfer-state-carries-a-shape.md)). `read_shape_absent` is the reader of an optimizer that learns none.

::: l2co_optimizers.build_warm_write_fn

::: l2co_optimizers.read_shape_absent

::: l2co_optimizers.sanitize_warm_bundle

::: l2co_optimizers.clamp_warm_sigma

::: l2co_optimizers.warm_init_scale

::: l2co_optimizers.warm_inverse_curvature

::: l2co_optimizers.warm_population

::: l2co_optimizers.WARM_SIGMA_LOWER

::: l2co_optimizers.WARM_SIGMA_UPPER
