---
status: accepted
---

# The `warm` transfer state

> ADR 0017 changes the writers of `lbfgs`, `bfgs`, `dfp`, `nonlinearcg`,
> `trustconstr`, `ipopt` and the mutation GAs. The rest of this ADR
> stands.

A switch hands control from one optimizer to the next. Today the
incoming optimizer gets the run's best point and the outgoing
optimizer's scale `sigma`, and nothing else. That is the `full`
transfer state. The run knows more than that: the gradient at the best
point, the other good points it evaluated, and its last step with the
gradient change along it (a secant pair). The `warm` transfer state
hands this over too.

The plan `plans/transfer-restart` (sections 3 and 4) decides what
`warm` means. l2co builds and applies it (l2co ADR 0019). This ADR
records the optimizer half: the new bundle slots, the checks, the sigma
clamp and the writers.

## Decision

### The bundle gets six slots

`TransferBundle` gets these fields. If a caller omits a field, it is
absent. So every caller that builds a bundle today keeps its layout.

| Field | Shape | Absent value |
|---|---|---|
| `g_best` | as `x` | all NaN |
| `archive_x` | as `x`, with a leading axis of `K` | `K = 0` |
| `archive_f` | `(K,)` | `K = 0` |
| `archive_g` | as `archive_x` | `K = 0` |
| `last_step` (`s`) | as `x` | all NaN |
| `last_grad_change` (`y`) | as `x` | all NaN |

Under `warm`, `x` is the last point of the outgoing optimizer, not the
best point of the run. `f` is its measured loss and `g_best` is the
gradient at `x`. See the 2026-12-30 update below.

An archive row that is all NaN is empty. The `full` writers do not read
these fields. `full` stays byte-identical.

### Every slot is checked on its own

`sanitize_warm_bundle(bundle, s0)` replaces each rejected value with
absence. A writer then reads only usable values or absence.

| Slot | Rejected | Result |
|---|---|---|
| `x`, `f` | any NaN or infinity | `moves_iterate` becomes false: the receiver resumes its own state |
| `sigma` | NaN, infinity, zero, negative | absent: the receiver keeps its own scale |
| `g_best` | mixed NaN and finite, any infinity | absent |
| archive row | non-finite `x` entry, non-finite `f` | the row is empty |
| archive gradient row | mixed or infinite | that row has no gradient. `x` and `f` stay |
| `mean` | any NaN or infinity | absent: the receiver starts at `x` |
| `s`, `y` | non-finite, `s = 0`, `s'y <= 0` | the pair is absent |

A usable sigma is clamped to `[1e-6 * s0, 100 * s0]` (`clamp_warm_sigma`,
`WARM_SIGMA_LOWER`, `WARM_SIGMA_UPPER`; see the update on the lower limit
below). `s0` is the receiver's init scale: what its own
scale reader reports on a fresh state. If the reader reports nothing
there, `s0` is the run's initial sampler scale
(`warm_init_scale(read_fn, init_state, sampler_scale)`). The floor
stops a collapsed sigma, for example `1e-32` from a converged L-BFGS,
from stalling a line search. The ceiling stops a diverged sender. The
confidence `conf_sigma` is ignored under `warm`.

### One `warm` writer per optimizer

`warm_write_fn(bundle, opt_state, key, s0) -> opt_state` is built by
`build_warm_write_fn(name, family, hyperparameters, ravel_fn)`, next to
the `full` writer. `UpdateClass`, `GradientParts` and `PopulationParts`
carry it. The writer sanitizes the bundle, runs the receiver's `full`
writer on it, and then runs a class-specific writer where there is one.
The key draws the rows a population receiver fills.

The writers live in `_src/warm_transfer.py`, outside `core`, because
they name optimizers. They read states by field name, as the `full`
writers do. The IPOPT and trust-constr writers are in their own
modules (`warm_seed`).

| Receiver | `warm` writer |
|---|---|
| a gradient optimizer with no row below | `full`, then on a jump: momentum (`mu`, `m`, `trace`) zeroed, a previous gradient (`prev_updates`, `previous_gradient`) set to `g_best` or zero. Adan also zeroes `g` and `v`. SM3 keeps its `mu`, which is its second moment. |
| Adam family (`ADAM_STYLE`, AdaMax) | on a jump with `g_best`: `m_hat = g` and `sqrt(v_hat) = lr * abs(g) / s`, with `s` sigma or `s0`, stored at the receiver's own count (at least 1). The scale reader then reads `s`. Without `g_best`: moments and count reset. |
| RMSprop | on a jump with `g_best`: `sqrt(nu) = lr * abs(g) / s`. Without: `nu = 0`. |
| Rprop | `full` (step sizes at RMS sigma), then on a jump with `g_best`: `prev_updates = step_sizes * sign(g)`, so the first iteration is a descent step, not a zero step. |
| LARS | as a gradient optimizer, but the trace is measured without the learning rate. LARS applies the rate before its trace, so the `full` writer is off by `1/lr`. `full` keeps that error, to stay byte-identical. |
| `lbfgs` | on a jump: the memory is cleared. With `g_best` and the pair: the stored point and gradient become `x - s` and `g_best - y` with `count = 1`, so the first update forms about `(s, y)` and scales by `s'y / y'y`. Otherwise: the first step's length through `scale_by_first_step` (ADR 0015). |
| `bfgs`, `dfp` | on a jump: the inverse Hessian becomes `h0 * I`, updated once with the pair by the receiver's own formula. Only a single-array parameter is written. |
| `trustconstr` | on a jump: `B = I / h0`, updated with the pair, `first` cleared so that scipy's `init_scale="auto"` does not rescale it. The trust radius is `sigma * sqrt(n)`. |
| `ipopt` | on a jump with `g_best`: `x` and `g_best` become IPOPT's last point, in its scaled units. The memory holds the pair, with `sigma = df * s'y / s's`, or is empty with `sigma = df / h0`. |
| DE, SHADE, PSO | on a jump: the population is `warm_population`: `x` and the archive rows, distinct, best first, then the gap filled around `x` at sigma (else `s0`). `x` always has a row. Filled rows have fitness `+inf`. PSO's personal bests are the same rows. `best_solution` and `best_fitness` take the best row when it is better. |
| gradientless descent, hill climbing, simulated annealing, both iAMaLGaM variants | on a jump: the point and the loss that the optimizer returns to or compares with become `x` and `f`. |
| TuRBO, RBF trust region | on a jump: `x` and the archive rows enter the model's ring buffer (rows it holds already drop out), the centre is `x`, the counters reset. With a usable sigma the region's size (`length`, `radius`) is sigma, clipped to the optimizer's bounds. |
| every other optimizer | `full` on the sanitized bundle |

`h0`, the size of a quasi-Newton receiver's first inverse Hessian, is
`warm_inverse_curvature(bundle)`. It is the first usable value of:

1. the pair: `s'y / y'y`.
2. the archive's mean loss gap above the lowest loss handed over (`f` or
   an archive row): `sigma**2 * d / (2 * mean_gap)`, the inverse of the
   mean curvature of a quadratic sampled at RMS width sigma per
   coordinate.
3. the first step: `sigma / rms(g_best)`, so that the first step
   `h0 * g` has RMS length sigma.

## Update 2026-12-30: `x` is the last point

l2co ADR 0031 now fills the `warm` bundle from the last point of the
outgoing optimizer. That is the last evaluated iterate of a gradient
optimizer, or the best row of the last generation of a population
optimizer. `x`, `f` and `g_best` all come from that point. The scale,
the secant pair and the archive already described the recent region.

The field keeps the name `g_best`, because a rename breaks every caller
that builds a bundle. The name is historical: the field is the gradient
at `x`. `full` still hands over the best point of the run.

An archive row can now be better than `x`. These parts assumed that `x`
is the best point, and they changed:

- `warm_population` and the trust-region writers kept only the best rows.
  `x` now always has a place, also when enough better rows exist to fill
  every place.
- The DE, SHADE and PSO writers compared `f` with `best_fitness`. They
  now compare the best row that they store.
- `warm_inverse_curvature` measured the loss gap above `f`. After a
  stall, most rows lie below `f`. It now measures the gap above the
  lowest loss handed over.
- Gradientless descent, hill climbing, simulated annealing and iAMaLGaM
  keep a record of their own best point or loss. If a returning receiver
  had a better record from an older place, the first two moved back there
  after one generation. A new writer sets the record to `x` and `f`.

These parts did not need a change:

- The mutation GAs store copies of `x` with loss `f`, a measured pair.
- The TuRBO and RBF centre is `x` with loss `f`. The centre moves when a
  new candidate beats `f`.
- The L-BFGS writer stores `x - s` and `g_best - y`. For a gradient
  sender, `x` is now always the current end of the pair, so the two
  agree also after a stall.

If `x` is the lowest loss handed over, the first three changes give the
same values as before.

## Update 2026-12-30: a distribution optimizer starts at the mean

An evolution strategy samples around a mean. The last point that it hands
over is the best sample of its last generation, and a sample is not the
center. In the round trip of vault card #366, the new center was 0.5 to
0.8 widths from the old one for most of these optimizers. For ARS,
OpenAI-ES, Persistent ES and Noise-Reuse ES it was further from the old
center than a fresh start.

`TransferBundle.mean` existed already (ADR 0015) and was empty under
`warm`. The switching loop now fills it from the outgoing optimizer's
`warm_start_read_fn`. The rule:

- If the bundle has a mean and the receiver samples around a mean, the
  receiver starts at that mean.
- For all other pairs, the receiver starts at `x`, as before. A gradient
  optimizer needs a point with a loss and a gradient.

`x` and `f` stay the last point and its measured loss. No path evaluates
the mean. `build_warm_write_fn` wraps the writer of each optimizer whose
`full` writer is the distribution writer, and changes only the field
`mean`. So a point that the receiver stores with a loss stays `x` with
`f`:

- Gradientless descent and hill climbing move their mean to the best point
  that they recorded, after each generation. They sample one generation
  around the sender's mean. If no sample beats `f`, they go on from `x`.
- Simulated annealing compares its next sample with `f`, although it
  starts at the mean, because the loss there is not known.
- Both iAMaLGaM variants count an improvement against `f`.

In the round trip, the mean of all 23 distribution optimizers now comes
back exactly, at each of the 2320 snapshots that count.

Risk: nothing measured the loss at the mean. On a function with many local
minima it can lie in a worse place than the samples.

## Update 2026-12-30: the lower limit on sigma is `1e-6 * s0`

The lower limit was `s0 / 100`. A search that converges has a small width
for a good reason, and this limit made it wide again. The round trip of
vault card #366 writes an optimizer's state to the bundle and reads it
into a fresh copy of the same optimizer. At `d = 10` the limit was active
in 35 % of the snapshots of CR-FM-NES, 69 % of MR15-GA, 47 % of Rprop and
77 % of L-BFGS. There the new width was 4 to 277 times the old one.
Without the limit it was 1.0 to 1.4 times the old one.

The limit still exists, because a converged L-BFGS can report a sigma
such as `1e-32`, and the receiver then does not move. `1e-6 * s0` is
above the rounding error of a `float64` point. In `float32` a step of
that size is close to the rounding error of a point of size 1.

`WARM_SIGMA_RANGE` set both limits. `WARM_SIGMA_LOWER` and
`WARM_SIGMA_UPPER` replace it. Each is a factor of `s0`. No sibling
package used the old name.

With the new limit, the width of CR-FM-NES comes back within 1.1 % at
every snapshot, at `d = 10` and at `d = 40`. At `d = 10`, the median ratio
of the new to the old width goes from 5.1 to 1.03 for MR15-GA. The median
ratio of the next step length goes from 2.5 to 1.02 for Rprop. For L-BFGS
the median stays at 2.7, because its step pairs set its next step, not
sigma.

The writers that divide by sigma stay finite at the new limit, in
`float32` too (`test_the_smallest_sigma_stays_finite`).

Risk: a sender that stalled in a bad region now hands over a very narrow
search, and the receiver can fail to leave that region. The clearest case
is L-BFGS to CR-FM-NES or MR15-GA. A round trip cannot show this, because
its sender and receiver are the same optimizer. If it occurs, a limit that
depends on the sender is the alternative: keep `s0 / 100` after L-BFGS.

## Consequences

- No run changes. `full` keeps its writers. A switching loop uses
  `warm` only after l2co and rl2co call `warm_write_fn` (plan section 8,
  items 2 and 3).
- `UpdateClass`, `GradientParts` and `PopulationParts` have one more
  static field. Random search's `UpdateClass` has no transfer ports, so
  its `warm_write_fn` is `None` too.
- `tests/test_warm_transfer.py` holds every switchable registry entry,
  on both construction paths, to one `warm` switch with each rejected
  value of the table above. The state keeps its structure, no NaN
  enters it, and the write equals the write of the documented fallback.

## Not done

- `lbfgsb` and `slsqp` take `x` through the reset only. The plan also
  asks for their first step, but it lives in scipy's Fortran workspace,
  which the stepped state holds as packed bits (ADR 0011). Their `warm`
  writer is the generic one.
- `ipopt` takes nothing without `g_best`: with no last point, IPOPT
  wipes its memory on its first update.
- `bfgs` and `dfp` with a pytree parameter keep their own start.
- The writers use `archive_g` only through the sanitizer. No receiver
  reads a per-row gradient yet.
- The Adam seed holds at the receiver's own count. A receiver with a
  short history mixes the next gradient in with a large weight, so the
  seed fades fast. A longer stored count keeps it, but it also changes
  the receiver's bias-correction schedule.
- The scale readers are unchanged. TuRBO's and the RBF searcher's
  readers still read the population spread, not the region's size,
  because a reader change changes `full`.

## Rejected

- Building `warm` from the `full` writers with a flag. The checks and
  the clamp then run under `full` too, which must stay byte-identical.
- Seeding the Adam family with a long count, so that the next gradient
  hardly moves the moments. It makes the receiver a sign-gradient
  method of step sigma for about `1 / (1 - b2)` steps, which nobody
  asked for.
