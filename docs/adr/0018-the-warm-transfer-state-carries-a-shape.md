---
status: accepted
---

# The `warm` transfer state carries a shape

A search learns which directions are wide and which are narrow. ADR 0012
calls this its shape. Until now a `warm` switch dropped it. A round trip
through the transfer state (box card #362) gave the shape fields of all nine
optimizers with a shape reader a loss of 1: as bad as a fresh start.

l2co ADR 0028 closed the transfer of shape on 2026-11-17, because it helped
in none of three runs. The user overrides that for `warm` on 2026-12-30:
`cold` covers the problems where a warmer start hurts, so `warm` can carry as
much as possible.

## Decision

**One slot.** `TransferBundle.shape` holds a `Shape` (ADR 0012): a diagonal,
the widest and the narrowest direction, their two stretches, the scale and a
presence flag per part. Its default has no part present. `sanitize_warm_bundle`
turns a part that is not finite or not positive into an absent part. `Shape`
and its helpers moved to `core/shape.py`, because the bundle and the readers
both need them.

**Readers.** `SwitchPorts.read_bundle_shape(opt_state, x)` returns the same
layout for every optimizer, so a `lax.switch` over a menu can call it. The
default is `read_shape_absent`. A part counts only after enough updates:
`generation_counter * rate >= 1`, with the evidence rates of ADR 0012. At
d = 10 and the default population that is 53 evaluations for the diagonal of
CR-FM-NES, 785 for its direction, and 282 for CMA-ES. For d < 5, CR-FM-NES's
own rate for `v` is negative, so it never reports a direction there.

**L-BFGS reads its step pairs** (`shape_from_pairs`). This departs from ADR
0012 in two points:

- The residual limit of the diagonal fit is 0.25, not 0.5. At 0.5 a wrong
  diagonal passed on a rotated function.
- The directions come from the inverse Hessian that the pairs build with BFGS
  updates, not from a direct fit in the span of the steps. The steps are
  nearly parallel, and the direct fit was much worse.

On separable quadratics the result is exact from 4 steps. On a rotated
ellipsoid it is a small gain: the distance to the true inverse Hessian goes
from 9.3 to about 8 after 20 steps. Early on Rosenbrock it is worse than no
shape.

**Writers.** Each runs after the `full` writer, only on a jump
(`moves_iterate`) and only when a part is present that the receiver can hold:

| Receiver | Takes | Written |
|---|---|---|
| cmaes, maes, xnes, iamalgamfull | all parts | `C`, `M`, `B`, `C` |
| crfmnes | the diagonal and the widest direction | `D`, `v` |
| sepcmaes, iamalgamunivariate | the diagonal | `C` |
| snes, simplees, pgpe, des | the diagonal | `std` per coordinate |
| rprop | the diagonal | ratios of `step_sizes`, within its bounds |
| bfgs, dfp | all parts | the first inverse Hessian, before the pairs of ADR 0017 |

**The shape carries no width.** After the write, the RMS width per coordinate
is sigma, computed from how each `_ask` samples. Three details follow:

- CR-FM-NES rescales `D (I + v vᵀ) D` to determinant 1 at each `tell` and
  leaves `std` alone. The writer does that rescaling first. Otherwise the
  width would jump one generation later.
- Without a direction, CR-FM-NES keeps its own `v`. Its update divides by
  `|v|`, so zero is not possible.
- iAMaLGaM samples with `C` plus a round part `std`. The writer puts the whole
  width in `C` and sets `std` to 0. Its next `tell` sets `std` from its
  schedule.

**A returning receiver takes the sender's shape** when one is present, and
otherwise keeps its own. `diag_scale` stays for the `diag_step` variant, and
no `warm` writer reads it.

## Consequences

- `full` and `cold` are unchanged.
- Round trip at d = 10. "Shape distance" ignores the overall scale of a
  matrix, which `std` carries. 0 is identical.
  Measured before `warm` moved its start to the last point (ADR 0016), which
  does not change what a shape write does.

| Optimizer | Shape distance before | after |
|---|---|---|
| crfmnes | 1.544 | 0.000 |
| sepcmaes | 0.597 | 0.000 |
| snes | 1.458 | 0.000 |
| simplees | 0.447 | 0.000 |
| xnes | 0.441 | 0.000 |
| iamalgamunivariate | 0.247 | 0.000 |
| cmaes | 1.414 | 1.026 |
| maes | 1.572 | 1.065 |
| iamalgamfull | 0.391 | 0.295 |

- CMA-ES, MA-ES and iAMaLGaM-full keep most of their distance: the shape
  holds two directions, and their matrix holds d.
- iAMaLGaM comes back at 0.8 times its true width, and before at 1.0. Its
  scale reader reports only `C`, but it samples wider than that. Before, a
  writer with the opposite error hid this. `full` uses the same reader, so
  this record does not change it.

## Not done

- `rprop`, `bfgs` and `dfp` take a shape and send none. ADR 0012's curvature
  record for the gradient optimizers is not built. The step sizes of Rprop are
  not a shape: they do not follow the curvature (ADR 0012, "Update
  2026-12-30").
- `lmmaes`, `rmes` and `neldermead` are receivers in ADR 0012, but not here.
- L-BFGS and the Adam family take no shape, for the reasons in ADR 0012.
- Nobody measured whether the shape improves the final loss of a run.

## Update 2026-12-30: PGPE and DES send their widths

Box card #382 found the rates of both (`std_lr` and `lr_std`, ADR 0012). They
now have the reader of SNES and SimpleES, and their shape counts from 10
updates with the default rate.

Round trip at d = 10, as the median over 10 seeds, 3 functions and 4 moments
of a run. The loss is 0 when the field comes back and 1 when it is lost.

| Optimizer | Loss of the profile before | after |
|---|---|---|
| des | 1.00 | 0.00 |
| pgpe | 1.00 | 0.00 |
| rprop | 1.00 | 1.00 (no shape, ADR 0012) |

After only 5 updates the loss stays 1.00, because the evidence is too small.
Every number of a `full` switch is the same as before.
