---
status: proposed
---

# IPOPT runs as a JAX port, stepped one evaluation at a time

`ipopt` is IPOPT, run through casadi, in both Hessian modes of modOpt's
CUTEst comparison (the `modopt` config group). Its C++ loop calls our
objective and cannot be paused after one evaluation, so ADR 0011 left it
off every switching menu. ADR 0013 did trust-constr; this ADR does the
same for IPOPT. On a task without a box, `ipopt` is replaced by a JAX
port of IPOPT's loop, under the same name, hash and hyperparameters, so
it can sit in a switching menu.

## What runs where

| Task | `hessian` | Runs |
|---|---|---|
| no box | `limited-memory` or `exact` | the JAX port (`_src/ipopt_port.py`); switchable |
| no box, stochastic loss (`pass_rng`) | `exact` | IPOPT through casadi; plain run |
| box | either | IPOPT through casadi (its barrier is then live); plain run |

The reasons are ADR 0013's: a box makes IPOPT's barrier and bound
multipliers matter, which the port leaves out; casadi takes each Hessian
on its point's own sample. `constraint_handling` stays `general`.

## What IPOPT reduces to, and what the port reproduces

With no box and no constraints, and the options `ipopt.py` passes
(`tol = 1e-300`, `acceptable_iter = 0`, `mu_init = 0.1`), IPOPT 3.14's
live code is short. Read from its source and confirmed on recorded runs:

- **Objective scaling** at the start: `100 / max|grad f(x0)|`, floored at
  `1e-8` (gradient-based scaling).
- **The direction.** Limited memory: L-BFGS with 6 pairs, initial matrix
  `sigma I` with `sigma = s.y / s.s` clipped to `[1e-8, 1e8]`, a pair
  skipped when `s.y <= sqrt(eps) |s||y|`, the memory reset after two
  skips. Exact: Newton with IPOPT's inertia correction (no perturbation
  first; then `1e-4`, or a third of the last one; times 100 the first
  time and 8 after, until `H + delta I` factors).
- **The line search.** With zero constraint violation the filter is an
  Armijo test (`eta_phi = 1e-8`, IPOPT's relative slack) on a halving
  step; a second-order correction after a rejected full step; the
  watchdog (after 10 shortened steps, 3 trial iterations); tiny steps
  taken unchecked.
- **The barrier parameter** is empty without bounds. In limited-memory
  mode it is fixed from the start. In exact mode its monotone update
  decides when the watchdog is reset, and ends the run: after a second
  tiny step in a row it must fall, and once it is at its floor IPOPT
  stops ("search direction becomes too small").
- **How a run ends.** A zero gradient; the tiny-step stop above (exact
  only); an invalid loss or gradient at the start, or an invalid
  gradient at a point the line search accepted, or an invalid Hessian.
  The limited-memory variant otherwise runs to the budget. In every
  case IPOPT returns the last accepted point, which the port then
  re-evaluates to the budget, as the casadi driver does.
- **Evaluation errors.** A NaN loss at a trial halves the step, without
  a second-order correction, and stops the watchdog.
- **The cache.** IPOPT often asks for the point it just evaluated (a tiny
  step that does not move, a repeated correction); the driver answers it
  without an evaluation, and so does the port, inside one `update`. The
  casadi driver stops IPOPT after 1000 iterations without an evaluation;
  so does the port.

The exact Hessian is one evaluation, as in ADR 0013: IPOPT asks for it
once per iteration, at the iterate, after the convergence test; the port
then returns a zero step, the loop evaluates that point again (one
history entry, billed 1), and `update` takes `jax.hessian` there.

## How faithful it is

The tests (`tests/test_ipopt_port.py`) record IPOPT through casadi,
point by point, on sphere, a 1e6-conditioned ellipsoid, Rosenbrock and
Rastrigin at d = 2, 10, 40, with 300 evaluations:

- **Exact Hessian.** The port evaluates IPOPT's points, its Hessian
  requests included, on all 12 cases to 1e-8 (11 to 1e-10; Rosenbrock
  d = 40 drifts from evaluation 116, to at most 4e-9). Where IPOPT stops,
  the port stops at its point.
- **Limited memory.** The port evaluates IPOPT's points to 1e-10 over the
  whole budget on 8 cases, and over at least the first 30 evaluations on
  the other 4 (the earliest drift is at evaluation 34).

The limited-memory drift has one source the port cannot remove. IPOPT's
second-order correction solves the same system again without iterative
refinement, so its point differs from the rejected trial only by
rounding inside MUMPS: almost always enough to cost an evaluation, and
occasionally bit for bit the same point, which is then free. The port
re-evaluates the rejected point (billed one) whenever the quasi-Newton
matrix holds a pair, and treats it as free while the matrix is still
`sigma I`, where the two solves do agree. That matched IPOPT's choice in
220 of 225 corrections in the spike. A run that differs at one of them
is one evaluation out of step from then on, and drifts.

The limited-memory direction is applied by the two-loop recursion, which
is the same matrix as IPOPT's in `O(m n)`; IPOPT's MUMPS solve rounds
differently from both, and the fidelity above is unchanged against a
dense solve.

Under `vmap` the batched linear algebra rounds differently from a single
run; lanes agree with single runs to rounding, not to the bit, and the
exact variant computes a Hessian on every step.

What the drift means for data: the databank's `ipopt` cells
(`databank/cutest.zarr`, both Hessian modes, 467 tasks x 25
realizations each) came from IPOPT through casadi. A rerun gives the
port's trajectory: IPOPT's own with the exact Hessian, IPOPT's on
well-conditioned problems and a comparable one otherwise with limited
memory. Regenerating the two schedules is a separate, confirmed job,
like `trustconstr`'s (ADR 0013).

## Rejected

- **Dropping the second-order correction** (a plain L-BFGS with IPOPT's
  constants): it reaches as good a loss on the same budget, but it is
  not IPOPT's evaluation accounting, and `ipopt` is a named baseline.
- **A new name beside casadi's**, **refusing a box**, **a Hessian
  channel from the consumers**: as in ADR 0013.

## Follow-ups

- Port the barrier and bound handling, so `ipopt` is switchable on a
  boxed task.
