---
status: accepted
---

# The `warm` writers read the archive

A `warm` switch hands the incoming optimizer the best points of the run
with their losses and gradients (the archive) and the last step's length
(`sigma`), next to one step pair (ADR 0016). A study wrote each
optimizer's own state to this bundle and read it back (vault card #362).
It found 33 state fields that the bundle can already restore, but that no
writer used. This ADR uses them where that changes what the optimizer
does next. The bundle gets no new field for this.

> Earlier `warm` results do not reproduce. The new writers replace the
> old ones, without a flag. `full` and `cold` stay byte-identical.

> Update 2026-12-30: the pairs follow the order in time. See below.

## Decision

### Step pairs come from the archive

A step pair `(s, y)` is a step and the change in gradient along it. It
measures curvature. `warm_secant_pairs(bundle, limit)`
(`_src/core/secant_pairs.py`) builds pairs like this:

1. Take the archive rows that have a gradient.
2. Order them by the time of their evaluation (`archive_order`). If one
   of them has no time, order them from the worst loss to the best. For a
   method that goes downhill, this is close to the order in time.
3. Take the difference of each pair of neighbors.
4. Keep a pair if it is finite, if `s'y > 1e-8 |s| |y|`, and if the step
   is longer than `1e-8 max(|x|, 1)`. A shorter step measures rounding.
5. Add the bundle's own pair as the newest. An equal pair counts once.
6. If more than `limit` pairs remain, keep the newest.

| Receiver | What it does with the pairs |
|---|---|
| `lbfgs` | The older pairs fill its memory, oldest first. The newest is stored as "the last point", so that the first update forms it, as before. |
| `bfgs`, `dfp` | Its inverse Hessian is `h0 * I`, updated with each pair in turn by its own formula. |
| `trustconstr` | Its Hessian is `I / h0`, updated with each pair in turn. |
| `ipopt` | The pairs fill its limited memory, in its scaled units. |

If the bundle has no usable pair of its own, `h0` comes from the newest
pair of the archive. With no gradient in the archive, for example after a
population optimizer, the result is the single pair of ADR 0016 or its
fallback.

### The mutation GAs get the archive as parents

`mr15ga`, `samrga` and `gesmrga` mutate stored parents. ADR 0016 made
every parent a copy of the best point. Now the distinct archive rows are
the parents, best first, and each keeps its own loss. If the archive has
fewer rows than the population, copies of `x` with loss `f` fill the
rest.

### The first line-search length comes from sigma

The first step of `bfgs`, `dfp` and `nonlinearcg` now has RMS length
sigma. For `nonlinearcg` the length is `sigma / rms(d)`, with `d` its
first direction (next section). `bfgs` and `dfp` step along `-H g`. For them sigma can only
shorten the step, because one whole quasi-Newton step is the natural one.

optimistix's backtracking search returns its own first length on a
solver's first step and ignores its state. `RecordingSearch` now returns
the length in the state. Both are equal unless a `warm` switch wrote
another one, so no other run changes. The strong-Wolfe search of `bfgs`
(ADR 0005) computes its first length from the gradient and is unchanged.

### `nonlinearcg` keeps its previous direction

This method mixes its previous direction into the next one. The study
found that the field is lost, although the bundle's step pair can restore
it. The step `s` is the direction times a step length. An exact line
search takes the length `s'y / |g_prev|^2`, where `g_prev` is `g_best -
y`. So the writer stores `g_prev` and the direction `s |g_prev|^2 / s'y`.
With the default Polak-Ribiere rule the first direction is then `-g +
(g'y / s'y) s`, which does not depend on the true length. Without a pair
the direction stays zero and the first step is along `-g`, as before.

## Fields that stay as they are

A field is worth a write only if it changes the next proposal. The study
named 19 more fields to examine. Two of them, in `nonlinearcg`, are fixed
above. For the other 17 a write changes nothing. `tests/test_warm_transfer.py::TestUnreadFields` writes a
wrong value into each and gets the same proposals.

| Field | Why a write changes nothing |
|---|---|
| the stored gradient of `bfgs`, `dfp`, `nonlinearcg`, `trustconstr`, `ipopt` (5) | The optimizer first evaluates `x` and stores the gradient it measures there. |
| `g_last` of `lbfgsb`, `slsqp` (2) | The first evaluation replaces it. |
| `S`, `Y`, `theta` of `lbfgsb` and `buffer` of `slsqp` (4) | scipy's routine starts with a "start" call that clears its workspace. |
| the population and losses of `simplega`, `diffusionevolution` (6) | The switch gives them a population to evaluate before they propose. They replace the stored one with it. |

## Update 2026-12-30: the order in time

The first version ordered the rows by loss, because the bundle did not
hold the time. `TransferBundle.archive_order` now holds it: one number per
row, where a larger number is later. l2co fills it from the ring buffer of
its `WarmRecord`. A point that the run evaluated twice has the time of its
last evaluation. The rows stay sorted by loss, because the population
writers use that order. An empty or rejected row has no time.

The archive holds the `K` best rows, not the last `K`. If the run
evaluated a bad point between two rows, that point is missing, and the
pair over the gap is not a step of the run. It is still a step pair: it
measures the curvature between two points of the region.

The gain is small. The round trip of vault card #366 measures how much of
the memory of L-BFGS is lost: 0 is all of it back, 1 is no better than a
fresh start. The archive holds 10 rows at `d = 10` and 16 at `d = 40`.

| | Order by loss | Order in time | Last `K` rows instead of the best |
|---|---|---|---|
| `d = 10`, steps and gradient changes | 0.71 | 0.71 | 0.50 |
| `d = 40`, steps | 1.01 | 0.80 | 0.51 |
| `d = 40`, gradient changes | 0.91 | 0.80 | 0.51 |

The curvature estimates of `bfgs`, `dfp` and `trustconstr` do not change
in the median, with an archive of 10 rows. For `ipopt` the loss of the
gradient changes goes from 15.5 to 14.4.

The last column is a measurement only. That choice of rows gives a
population receiver other points: the memory of L-BFGS gains, but the
parents of MR15-GA are lost (0.30 to 1.00 at `d = 10`), because its rows
have no gradient. It needs a decision first.

## Consequences

- The archive needs at least two rows with a gradient. Its number of
  rows `K` is the largest population size in the menu, and at least 10
  (l2co's `warm_archive_size`, l2co ADR 0031). Before 2026-12-30 there
  was no minimum: a menu of only gradient optimizers had `K = 1`, and
  the single pair of ADR 0016 was all they got.
- `ipopt` stores `Y` in units of its objective scale `df`, which each
  run fixes at its own starting point. The `Y` of a sender and of its
  receiver therefore differ by the ratio of their `df`. The direction
  does not depend on `df`. Divide `Y` by `df` before you compare two
  states (l2co ADR 0031 has the measurement).
- One switch into `bfgs`, `dfp` or `trustconstr` costs up to `K` rank-two
  updates, `O(K d^2)` to `O(K d^3)`, once.

## Rejected

- Curvature from losses only, for the rows of a population optimizer. It
  needs a model fit, not a difference.
- Letting sigma make the first quasi-Newton step longer than one whole
  step. The inverse Hessian then no longer decides the length.
