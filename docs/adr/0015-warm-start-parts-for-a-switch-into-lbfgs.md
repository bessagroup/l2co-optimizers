---
status: accepted
---

# Warm-start parts for a switch into L-BFGS

l2co ADR 0030 names five warm starts for a switch into L-BFGS. A warm
start is the starting state that a switch gives the incoming optimizer.
Three of the five need something that only an optimizer can supply:

- `mean` starts L-BFGS at the outgoing distribution's mean.
- `sigma_step` and `diag_step` make the first trial step of L-BFGS
  have RMS length sigma. `diag_step` also shapes that step per
  coordinate.
- `top_m` runs `m` independent L-BFGS runs in parallel.

This ADR records how this package supplies those parts. The switching
layer that selects and applies a variant stays in l2co and rl2co
(l2co ADR 0019, l2co ADR 0030).

## Decision

### The bundle carries a mean and a diagonal shape

`TransferBundle` gets two fields, both with the structure of `x`:

- `mean`: the outgoing search distribution's mean. NaN when the
  outgoing optimizer has none. l2co's `warm_start_point` reads a
  non-finite mean as "no mean" and uses the best point.
- `diag_scale`: the square root of the outgoing diagonal covariance,
  normalized to RMS 1. If the outgoing optimizer has none, it is all
  ones, and `diag_step` is then equal to `sigma_step`.

If a caller omits the fields, they get these "absent" values. So every caller that builds a bundle today keeps its layout, and a
`lax.switch` over old and new readers agrees leaf for leaf.

A separate reader fills them: `warm_start_read_fn(opt_state, x) ->
(mean, diag_scale)`, built by `build_warm_start_reader(name, family,
unravel_fn)`. `UpdateClass`, `GradientParts` and `PopulationParts`
carry it. The scale reader keeps its `(sigma, conf)` output, because
l2co and rl2co consume that output in many places. The warm-start
reader takes `x` because a reader without a mean must still return
NaN in the structure of a solution.

Every optimizer whose scale reader is `distribution` gets the
distribution warm-start reader. All other optimizers get
`read_warm_start_absent`. The distribution reader reads:

| Optimizer | `diag_scale` before normalization |
|---|---|
| Sep-CMA-ES | `sqrt(C)` |
| CMA-ES | `sqrt(diag C)` |
| CR-FM-NES | `D * sqrt(1 + v^2)` |
| SNES, and others with no shape field | `abs(std)` per coordinate (ones for a scalar `std`) |
| MA-ES, xNES, and others with an unrecognised shape field | ones |

These are the same fields that the scale reader already interprets
(`_diag_variance_factor`). The scale reader is the RMS of the same
per-coordinate widths, so the two readers cannot disagree on which
fields hold the shape. A non-finite or zero shape reads as ones.

No writer reads `diag_scale`. l2co ADR 0013 closed shape transfer for
the general handshake, and it stays closed there. Only the `diag_step`
warm start reads this field.

### L-BFGS has a first-step stage

`stock_lbfgs` and `lbfgs_per_eval_key` are now the `optax.lbfgs` chain
with one more stage, `scale_by_first_step`, between the scaling and the
line search. Its state holds `first_step_scale`, a per-coordinate scale
`s = sigma * D` shaped like the parameters.

- While `s` is zero, the default, the stage passes the direction
  through unchanged. A run is then bit-identical to `optax.lbfgs`
  (`tests/test_lbfgs.py`, `tests/test_warm_start_parts.py`).
- When `s` is finite and not zero, the next update returns
  `-sigma * (D * g) / rms(D * g)`, with `sigma = rms(s)` because `D`
  has RMS 1. The stage then clears `s`. With the line search's `"one"`
  initial guess, the first trial step has RMS length sigma. Every
  later step is plain L-BFGS.

`write_first_step(bundle, opt_state, shaped=False)` writes
`bundle.sigma` into the state. If `shaped` is true, it writes
`bundle.sigma * bundle.diag_scale`. A caller writes it after the reset, because the reset clears it.
A bundle with no usable scale writes zero, which changes nothing.

The stage uses the `grad` extra argument. Every caller in the L2CO
ecosystem passes `grad`. Without it, the stage uses the negated
incoming direction, which is a multiple of the gradient on the first
step after a reset.

### L-BFGS with popsize m > 1 runs m independent members

Before this change, an `lbfgs` built with `popsize > 1` kept one state
from member 0 and failed on its first step. Now:

- The registry factory `lbfgs_update` vmaps the single-member step over
  the members (`lbfgs_per_member_fn`). Each member has its own state and
  line search, and its own key on a stochastic task. A step bills the
  sum of the members' trials. `max_fevals_per_step` is `m` times the
  single-member bound.
- `optimizer_parts` wraps the transform in `per_member` for `lbfgs`
  (`PER_MEMBER_OPTAX`). `GradientParts.popsize` is then `m`, and
  `params`, `value` and `grad` carry a leading member axis. `value_fn`
  is shared and is called on one member's parameters.
- `step_fevals` sums the per-member line-search counts, so the parts
  path bills the same way.

Under `vmap`, a member whose line search finishes early stops changing
while the others run. Its own trial count stays its own, so the billed
total is the sum of real trials. The compute is not saved: the
finished lanes still run the loop body.

Every other gradient optimizer with `popsize > 1` keeps today's
behaviour: one state, and a population of one on the parts path.

## Consequences

- No existing run changes. The new bundle fields default to "absent",
  the first-step scale defaults to zero, and `lbfgs` with `popsize > 1`
  did not run before.
- The L-BFGS state has one more element in its chain tuple. Code that
  reads it by field name (`optax.tree.get`) is unaffected. Code that
  indexes the chain tuple by position sees the line search one place
  later.
- The variants still do not change a run on their own. Two follow-ups
  make them reachable:
  - l2co: `SubOpt` must carry `warm_start_read_fn` from the parts, as
    it carries `transfer_read_fn`.
  - rl2co: the scripted wrapper builds the bundle with
    `warm_start_read_fn`, calls `write_first_step` after the reset, and
    needs a per-member branch for a `GradientParts` with `popsize > 1`.
    Its grad branch today reads slot 0 only.

## Rejected

- Widening the scale reader's output to four values. That change
  touches every reader, every `lax.switch` over readers and every
  caller in l2co and rl2co at once, for two fields that only one
  target optimizer reads.
- Reusing the switch ports' `Shape` (ADR 0012) for `diag_scale`. A
  `Shape` has determinant 1 and splits off the widest and narrowest
  directions. Its `diagonal` is not `sqrt(diag C)` for a full CMA-ES
  covariance, and l2co ADR 0030 specifies `sqrt(diag C)`.
- A first-step option as a constructor hyperparameter. The scale is
  known only at switch time, after the L-BFGS state exists, so it must
  be in the state.
