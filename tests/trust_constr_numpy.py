"""
A numpy twin of the trust-constr port, bitwise equal to scipy (ADR 0013).

:mod:`l2co_optimizers._src.trust_constr` reproduces scipy's
``minimize(method="trust-constr")`` without constraints rule for rule.
This module does the same in numpy, with the BLAS calls scipy makes
(``symv`` and ``syr`` on the upper triangle of the BFGS matrix,
``np.linalg.norm``, ``np.dot``), so it evaluates exactly the points scipy
evaluates. The tests use it twice:

* against scipy, bitwise: the rule set is complete;
* against the JAX port, one step at a time from the same state: the port
  implements those rules. The two differ only in the order floating-point
  products are summed.

Field names follow :class:`~l2co_optimizers._src.trust_constr.
TrustConstrState`. The exact Hessian is taken here as soon as scipy asks
for it; the JAX port spends one more step on it.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

import math
from collections.abc import Callable

# Third-party
import numpy as np
from numpy.linalg import norm
from scipy.linalg import get_blas_funcs

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

_symv = get_blas_funcs("symv", dtype="d")
_syr = get_blas_funcs("syr", dtype="d")

XTOL = 1e-15


def _sphere_intersection(z, d, r, entire_line):
    """scipy's ``sphere_intersections``: the far root, and a hit flag."""
    if norm(d) == 0:
        return 0.0, False
    a = np.dot(d, d)
    b = 2 * np.dot(z, d)
    c = np.dot(z, z) - r**2
    disc = b * b - 4 * a * c
    if disc < 0:
        return 0.0, False
    sq = np.sqrt(disc)
    aux = b + math.copysign(sq, b)
    ta, tb = sorted([-aux / (2 * a), -2 * c / aux])
    if entire_line:
        return tb, True
    if tb < 0 or ta > 1:
        return 0.0, False
    return min(1, tb), True


def _projected_cg(H_dot, c, radius):
    """scipy's ``projected_cg`` without constraints."""
    n = c.shape[0]
    x = np.zeros(n)
    r = H_dot(x) + c
    p = -r
    H_p = H_dot(p)
    rt_g = norm(r) ** 2
    tol = max(min(0.01 * np.sqrt(rt_g), 0.1 * rt_g), 1e-25)
    for _ in range(n):
        if rt_g < tol:
            break
        pHp = H_p.dot(p)
        if pHp <= 0:
            alpha, ok = _sphere_intersection(x, p, radius, True)
            if ok:
                x = x + alpha * p
            break
        alpha = rt_g / pHp
        x_next = x + alpha * p
        if np.linalg.norm(x_next) >= radius:
            theta, ok = _sphere_intersection(x, alpha * p, radius, False)
            if ok:
                x = x + theta * alpha * p
            break
        r = r + alpha * H_p
        rt_g_next = norm(r) ** 2
        p = -r + (rt_g_next / rt_g) * p
        x = x_next
        rt_g = norm(r) ** 2
        H_p = H_dot(p)
    return x


class TrustConstrTwin:
    """trust-constr without constraints, one evaluation per ``tell``.

    ``x`` is the point to evaluate next; ``tell(f, g)`` takes its loss
    and gradient. ``hessian_fn`` makes it the exact variant.
    """

    def __init__(
        self,
        x0: np.ndarray,
        hessian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        initial_tr_radius: float = 1.0,
    ):
        n = x0.shape[0]
        self.hessian_fn = hessian_fn
        self.x = np.array(x0, dtype=np.float64)
        self.xa, self.fa, self.ga = self.x, 0.0, np.zeros(n)
        self.B = np.eye(n)
        self.first = hessian_fn is None
        self.xe, self.fe, self.ge = self.x, 0.0, np.zeros(n)
        self.radius = initial_tr_radius
        self.penalty = self.prev_penalty = 1.0
        self.d, self.pred = np.zeros(n), 0.0
        self.best_x, self.best_f = self.x, np.inf
        self.started = False
        self.done = False
        #: Points the Hessian was taken at, in order (exact only).
        self.hessian_points: list[np.ndarray] = []

    @property
    def B_full(self) -> np.ndarray:
        """``B`` as a full symmetric matrix (BFGS keeps its upper half)."""
        if self.hessian_fn is not None:
            return self.B
        return np.triu(self.B) + np.triu(self.B, 1).T

    def _H_dot(self, p):
        if self.hessian_fn is None:
            return _symv(1, self.B, p)
        return self.B.dot(p)

    @staticmethod
    def _auto_scale(s, y):
        s2, y2, ys = np.dot(s, s), np.dot(y, y), np.abs(np.dot(y, s))
        if ys == 0.0 or y2 == 0 or s2 == 0:
            return 1
        return y2 / ys

    def _bfgs(self, s, y):
        if np.all(s == 0.0) or np.all(y == 0.0):
            return
        if self.first:
            self.B *= float(self._auto_scale(s, y))
            self.first = False
        sy = np.dot(s, y)
        Bs = _symv(1, self.B, s)
        sBs = Bs.dot(s)
        if sBs <= 0.0:
            self.B = self._auto_scale(s, y) * np.eye(len(s))
            Bs = _symv(1, self.B, s)
            sBs = Bs.dot(s)
        if sy <= 1e-8 * sBs:
            return
        self.B = _syr(1.0 / sy, y, a=self.B)
        self.B = _syr(-1.0 / sBs, Bs, a=self.B)

    def _take_hessian(self, x):
        self.hessian_points.append(np.array(x, copy=True))
        self.B = self.hessian_fn(x)

    def _judge(self, x_new, f_new, g_new):
        ratio = (self.fa - f_new) / self.pred
        dn = norm(self.d)
        if ratio >= 0.9:
            self.radius = max(7.0 * dn, self.radius)
        elif ratio >= 0.3:
            self.radius = max(2.0 * dn, self.radius)
        elif ratio < 1e-8:
            reduced = (1 - 1e-8) / (1 - ratio) * dn
            if reduced >= 0.5 * self.radius:
                self.radius *= 0.5
            elif reduced >= 0.1 * self.radius:
                self.radius = reduced
            else:
                self.radius *= 0.1
        if ratio >= 1e-8:
            self.xa, self.fa, self.ga = x_new, f_new, g_new
            if self.hessian_fn is not None:
                self._take_hessian(x_new)
        else:
            self.penalty = self.prev_penalty

    def _propose(self):
        radius_t = np.sqrt(self.radius**2 - 0.0**2)
        d = _projected_cg(self._H_dot, self.ga, radius_t)
        qm = 1 / 2 * (self._H_dot(d)).dot(d) + self.ga.T.dot(d)
        self.prev_penalty = self.penalty
        if qm > 0:
            self.penalty = max(self.penalty, qm / ((1 - 0.3) * 1e-16))
        self.pred = -qm + self.penalty * 1e-16
        self.d = d
        return self.xa + d

    def tell(self, f: float, g: np.ndarray) -> np.ndarray:
        """Take the loss and gradient at ``x``; return the next ``x``."""
        if self.done:
            return self.x
        x = self.x
        if np.isfinite(f) and f < self.best_f:
            self.best_x, self.best_f = x, f
        if not self.started:
            self.started = True
            self.xa, self.fa, self.ga = x, f, g
            if self.hessian_fn is not None:
                self._take_hessian(x)
        else:
            if self.hessian_fn is None:
                self._bfgs(x - self.xe, g - self.ge)
            self._judge(x, f, g)
        self.xe, self.fe, self.ge = x, f, g
        while True:
            if self.radius < XTOL:
                self.done = True
                self.x = self.xa
                return self.x
            trial = self._propose()
            if not np.array_equal(trial, self.xe):
                if not np.all(np.isfinite(trial)):
                    self.done = True
                    self.x = self.best_x
                    return self.x
                self.x = trial
                return trial
            # scipy's cache: a trial at the point evaluated last costs no
            # evaluation and no BFGS update.
            self._judge(trial, self.fe, self.ge)


def run_twin(
    value_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    n_evals: int,
    hessian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, TrustConstrTwin]:
    """The ``n_evals`` points the twin evaluates, and the twin."""
    twin = TrustConstrTwin(np.asarray(x0, np.float64), hessian_fn)
    points = []
    for _ in range(n_evals):
        points.append(twin.x.copy())
        twin.tell(*value_and_grad(twin.x))
    return np.array(points), twin
