---
status: proposed
---

# trust-constr runs as a JAX port, stepped one evaluation at a time

`trustconstr` is scipy's trust-constr, one of the solvers of modOpt's
CUTEst comparison (the `modopt` config group). Until now it could only
run a whole budget on its own (ADR 0003): scipy's loop is pure Python
with no way to pause it after one evaluation, so ADR 0011 left it off
every switching menu. That blocked a question we want answered: does
switching from one of these solvers to another improve a run?

On a task without a box, trust-constr is a short, deterministic loop
(Byrd--Omojokun trust-region SQP with no constraints: a dense BFGS or
exact Hessian model, a trust region solved by projected conjugate
gradients, a ratio test). This ADR replaces it with a JAX port of that
loop, under the same name, hash and hyperparameters, so the entry can
sit in a switching menu. ADR 0011 rejected reimplementing these
solvers because they are baselines of a specific library; the port
keeps that purpose by following scipy rule for rule, and the tests hold
it to scipy (below).

## What runs where

| Task | `hessian` | Runs |
|---|---|---|
| no box | `bfgs` or `exact` | the JAX port (`_src/trust_constr.py`); switchable |
| no box, stochastic loss (`pass_rng`) | `exact` | scipy on ADR 0003's driver; plain run |
| box | either | scipy's interior-point method on ADR 0003's driver; plain run |

scipy itself is two algorithms under this name, SQP without a box and
interior point with one, so keeping the interior-point path on the
driver adds no new split. `constraint_handling` stays `general`. No
task set hands `trustconstr` a box today (l2co ADR 0020: only
`gaussian_meta` has one, and it does not run `trustconstr`); the
planned CUTEst bounded set would.

The stochastic case stays on the driver because the driver takes each
Hessian on the sample its point was evaluated with (ADR 0007), and the
port's Hessian step draws the next sample. On the switching path, where
the port has no driver to fall back on, `optimizer_parts` refuses
`hessian="exact"` with `pass_rng`.

## How the port steps

It follows ADR 0011's rule: `params` is always the point the solver
evaluates next. One transform backs the registry entry (through
`scipy_stepped._stepped_update`) and `optimizer_parts`.

- **scipy's cache.** scipy remembers its last evaluation. When a trial
  step proposes exactly that point, which happens up to ~17 times in a
  row near convergence, the iteration costs nothing: no evaluation, no
  BFGS update. The port runs such iterations inside one `update`.
- **BFGS after every evaluation**, a rejected trial included, from the
  previously *evaluated* point. Missing either rule makes the port drift
  from scipy within a few dozen evaluations.
- **The exact Hessian is one evaluation.** scipy asks for it at the
  starting point and after each accepted step. The port then returns a
  zero step: the loop evaluates the same point again, recorded and
  billed as one entry, and `update` takes `jax.hessian` there. The
  plain-run driver bills each Hessian the same way, so budgets compare.
  On the registry path the Hessian uses that step's sample; on the parts
  path the transform takes `jax.hessian` of the loss it was built on,
  without a sample, so a minibatched loss gets the full-data Hessian.
  Under `vmap` the Hessian is computed on every step and discarded where
  it is not wanted.
- **Run rules (ADR 0002).** Once the trust radius drops below
  `xtol = 1e-15`, the run re-evaluates the last accepted point, scipy's
  result, to the budget. A non-finite proposal ends the run at the best
  point evaluated. A NaN loss reaches the method and never becomes the
  best.
- **Precision.** The port computes in the loop's dtype; scipy always
  works in float64.
- **Switching.** Its transfer spec is `lbfgsb`'s: it reports the RMS of
  its last move and accepts no scale. l2co's handshake gives it `best` +
  `reset`, so the trust radius restarts at `initial_tr_radius` after a
  switch. Starting it from a carried scale is a follow-up experiment.

## How faithful it is

Not bitwise. The port sums floating-point products in another order
than numpy's BLAS calls, and an ill-conditioned or nonconvex problem
amplifies a last-bit difference into a different trajectory. The tests
separate the rules from the arithmetic in three layers
(`tests/test_trust_constr.py`):

1. **The rules.** `tests/trust_constr_numpy.py`, a numpy twin of the
   port using scipy's BLAS calls, evaluates exactly the points scipy
   evaluates, and takes Hessians at exactly the same points: 24 cases
   (sphere, a 1e6-conditioned ellipsoid, Rosenbrock, Rastrigin; d = 2,
   10, 40; BFGS and exact), 300 evaluations each.
2. **The port.** From the twin's state, each JAX step makes the twin's
   accept/reject decision and radius, and proposes a point whose
   distance from the twin's is within ten times what a one-ulp nudge of
   the twin's inputs produces (median, 99th percentile and maximum).
   Steps answered from scipy's cache are skipped: that cache compares
   points bit for bit, which two implementations from a copied state
   cannot share.
3. **End to end.** On the well-conditioned cases the registry run
   records scipy's losses to 1e-9 over all 300 evaluations. On the rest
   it drifts, as layer 2 predicts, and the test asks only for comparable
   progress (best loss within 10x of scipy's, plus 1e-6 of the start).

What the drift means for data: the databank's `trustconstr` cells
(`databank/cutest.zarr`, both Hessian modes, 467 tasks x 25
realizations each) came from scipy. A rerun gives the port's
trajectory: identical on well-conditioned problems, a different but
comparable one on ill-conditioned ones. Regenerating the two schedules
is a separate, confirmed job.

## Rejected

- **A new name beside scipy's** (`trustconstr_jax`): two entries for one
  algorithm, and every menu and databank comparison would have to pick.
- **Refusing a box**: no data needed it, but it would drop a working
  feature the CUTEst bounded set plans on.
- **A Hessian channel from the consumers** (l2co's `strategy_wrapper`,
  both rl2co wrappers): three repositories changed for one solver; the
  transform already receives the loss at construction.
- **A Hessian-vector-product CG**: cheaper under `vmap`, but scipy forms
  the dense matrix, so the trajectory would no longer be scipy's.

## Follow-ups

- Port the interior-point path, so `trustconstr` is switchable on a
  boxed task.
- Seed the trust radius from a carried scale after a switch.
- IPOPT gets the same treatment in its own ADR; its spike shows the
  exact variant ports closely and the limited-memory one only up to its
  second-order-correction step.
