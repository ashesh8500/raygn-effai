"""Textbook classical Gauss-Newton comparators with standard step-size control.

Implements three zero-hack classical Gauss-Newton baselines sharing the EXACT same finite-difference
Jacobian (`ray_gn.build_fd_stencil`, `ray_gn.accumulate_normal_equations`), action domain
(`core.ActionDomain`), loss (`l1` IRLS or `l2`), `PLAN_PATCH_POW` weighting (`problem.score.pw`),
and `ShapedObjective` support as `ray_gn.plan_gn_fd` (Ray-GN):

    gn_ls_backtrack  Gauss-Newton + standard sequential Armijo backtracking line search
                     (alpha in {1.0, 0.5, 0.25, 0.125}, one candidate per forward call).
    gn_ls_seq        Gauss-Newton + sequential extrapolating/backtracking line search
                     (tests alpha = 1.0, then sweeps 2, 4, 8, 16 sequentially stopping when
                     J stops decreasing or projection saturates; backtracks 0.25, 0.125 and
                     grows damping 10x on rejection). Algorithmic twin of Ray-GN isolating
                     the wall-clock speedup of batched parallel ray evaluation.
    gn_tr            Textbook Trust-Region Gauss-Newton (Nocedal & Wright, Algorithm 4.1)
                     with exact constrained trust-region subproblem
                         min_{||p||_2 <= Delta_k, U_k + p in C}  g^T p + 0.5 p^T H_GN p.

Each planner entrypoint follows `planners.py`'s `plan(problem, x0) -> (x, sims)` contract while
also supporting direct `plan_*(problem, cfg=...)` calls with default `U_0 = 0` start.

Environment variables (shared with ray_gn.py unless prefixed PLAN_TR_ / PLAN_GN_BT_):
    PLAN_LOSS            l1 (default, IRLS) or l2
    PLAN_FD_MODE         central (default) or forward
    PLAN_FD_STEP         finite-difference half-width in meters (default 0.02)
    PLAN_GN_ITERS        max GN linearizations (default 6 for H=1, 4 for H=5)
    PLAN_MAX_ROLLOUTS    hard rollout cap per planning call (default 250)
    PLAN_STEP_TOL        minimum trial step norm in meters (default 5e-4)
    PLAN_GN_LAMBDA_REL   initial LM damping relative to mean(diag(H_GN)) for gn_ls_seq (default 1e-3)
    PLAN_GN_BT_LAM_REL   small Tikhonov/LM safeguard for gn_ls_backtrack (default 1e-4)
    PLAN_GN_C1           Armijo sufficient-decrease constant for gn_ls_backtrack (default 1e-4)
    PLAN_TR_DELTA0       initial trust-region radius Delta_0 in meters (default 0.05)
    PLAN_TR_ETA          trust-region acceptance threshold eta (default 0.05)
    PLAN_TR_DELTA_MIN    minimum trust-region radius before stopping (default 1e-4)
    PLAN_TR_DELTA_MAX    optional upper bound on trust-region radius (default domain.radius)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import time
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

if __package__:
    from . import core, ray_gn
else:
    import core
    import ray_gn

ActionDomain = core.ActionDomain


# ── Configurations and results ─────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GNBacktrackConfig:
    """Configuration for Gauss-Newton with standard sequential Armijo backtracking."""

    loss: str = "l1"
    fd_mode: str = "central"
    fd_step: float = 0.02
    max_iters: int = 6
    max_rollouts: int = 250
    delta_frac: float = 0.1
    delta_floor: float = 1e-8
    lam_rel: float = 1e-4
    c1: float = 1e-4
    backtrack_alphas: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)
    step_tol_m: float = 5e-4
    qp_max_iters: int = 80
    qp_tol: float = 1e-10

    def __post_init__(self) -> None:
        if self.loss not in ("l1", "l2"):
            raise ValueError(f"PLAN_LOSS={self.loss!r}: expected 'l1' or 'l2'")
        if self.fd_mode not in ("central", "forward"):
            raise ValueError(f"PLAN_FD_MODE={self.fd_mode!r}: expected 'central' or 'forward'")
        if not (math.isfinite(self.fd_step) and self.fd_step > 0.0):
            raise ValueError(f"fd_step must be positive and finite, got {self.fd_step}")
        if self.max_iters < 0 or self.max_rollouts < 1:
            raise ValueError("max_iters must be >= 0 and max_rollouts >= 1")
        if not (math.isfinite(self.step_tol_m) and self.step_tol_m > 0.0):
            raise ValueError(f"step_tol_m must be positive and finite, got {self.step_tol_m}")
        if not (math.isfinite(self.lam_rel) and self.lam_rel > 0.0):
            raise ValueError(f"lam_rel must be positive and finite, got {self.lam_rel}")
        if not (math.isfinite(self.c1) and 0.0 <= self.c1 < 1.0):
            raise ValueError(f"c1 must lie in [0, 1), got {self.c1}")
        if not self.backtrack_alphas or any(not (math.isfinite(a) and 0.0 < a <= 1.0) for a in self.backtrack_alphas):
            raise ValueError(f"backtrack_alphas must be non-empty floats in (0, 1], got {self.backtrack_alphas}")


@dataclass(frozen=True)
class GNSeqLSConfig:
    """Configuration for Gauss-Newton with sequential extrapolating/backtracking line search."""

    loss: str = "l1"
    fd_mode: str = "central"
    fd_step: float = 0.02
    max_iters: int = 6
    max_rollouts: int = 250
    delta_frac: float = 0.1
    delta_floor: float = 1e-8
    lambda_init_rel: float = 1e-3
    extrap_alphas: Tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)
    backtrack_alphas: Tuple[float, ...] = (0.25, 0.125)
    sat_tol_m: float = 1e-6
    step_tol_m: float = 5e-4
    qp_max_iters: int = 80
    qp_tol: float = 1e-10
    max_reject_retries: int = 2
    reject_lam_mult: float = 10.0

    def __post_init__(self) -> None:
        if self.loss not in ("l1", "l2"):
            raise ValueError(f"PLAN_LOSS={self.loss!r}: expected 'l1' or 'l2'")
        if self.fd_mode not in ("central", "forward"):
            raise ValueError(f"PLAN_FD_MODE={self.fd_mode!r}: expected 'central' or 'forward'")
        if not (math.isfinite(self.fd_step) and self.fd_step > 0.0):
            raise ValueError(f"fd_step must be positive and finite, got {self.fd_step}")
        if self.max_iters < 0 or self.max_rollouts < 1:
            raise ValueError("max_iters must be >= 0 and max_rollouts >= 1")
        if not (math.isfinite(self.step_tol_m) and self.step_tol_m > 0.0):
            raise ValueError(f"step_tol_m must be positive and finite, got {self.step_tol_m}")
        if any(not (math.isfinite(a) and a > 1.0) for a in self.extrap_alphas):
            raise ValueError(f"extrap_alphas must be finite floats > 1.0, got {self.extrap_alphas}")
        if any(not (math.isfinite(a) and 0.0 < a < 1.0) for a in self.backtrack_alphas):
            raise ValueError(f"backtrack_alphas must be finite floats in (0, 1), got {self.backtrack_alphas}")


@dataclass(frozen=True)
class GNTRConfig:
    """Configuration for textbook Trust-Region Gauss-Newton (Nocedal & Wright, Algorithm 4.1)."""

    loss: str = "l1"
    fd_mode: str = "central"
    fd_step: float = 0.02
    max_iters: int = 6
    max_rollouts: int = 250
    delta_frac: float = 0.1
    delta_floor: float = 1e-8
    delta_0: float = 0.05
    delta_max: Optional[float] = None
    delta_min: float = 1e-4
    eta: float = 0.05
    shrink_thresh: float = 0.25
    grow_thresh: float = 0.75
    boundary_tol: float = 0.99
    step_tol_m: float = 5e-4
    tr_max_iters: int = 250
    tr_tol: float = 1e-10

    def __post_init__(self) -> None:
        if self.loss not in ("l1", "l2"):
            raise ValueError(f"PLAN_LOSS={self.loss!r}: expected 'l1' or 'l2'")
        if self.fd_mode not in ("central", "forward"):
            raise ValueError(f"PLAN_FD_MODE={self.fd_mode!r}: expected 'central' or 'forward'")
        if not (math.isfinite(self.fd_step) and self.fd_step > 0.0):
            raise ValueError(f"fd_step must be positive and finite, got {self.fd_step}")
        if self.max_iters < 0 or self.max_rollouts < 1:
            raise ValueError("max_iters must be >= 0 and max_rollouts >= 1")
        if not (math.isfinite(self.delta_0) and self.delta_0 > 0.0):
            raise ValueError(f"delta_0 must be positive and finite, got {self.delta_0}")
        if self.delta_max is not None and not (math.isfinite(self.delta_max) and self.delta_max > 0.0):
            raise ValueError(f"delta_max must be positive and finite, got {self.delta_max}")
        if not (math.isfinite(self.delta_min) and self.delta_min > 0.0):
            raise ValueError(f"delta_min must be positive and finite, got {self.delta_min}")
        if not (math.isfinite(self.eta) and 0.0 <= self.eta < self.shrink_thresh):
            raise ValueError(f"eta must lie in [0, shrink_thresh={self.shrink_thresh}), got {self.eta}")
        if not (0.0 < self.shrink_thresh < self.grow_thresh <= 1.0):
            raise ValueError("require 0 < shrink_thresh < grow_thresh <= 1")
        if not (math.isfinite(self.step_tol_m) and self.step_tol_m > 0.0):
            raise ValueError(f"step_tol_m must be positive and finite, got {self.step_tol_m}")


@dataclass
class ClassicalGNResult:
    """Output and telemetry of one classical Gauss-Newton optimization call."""

    best_X: torch.Tensor        # [R, 3] CPU float32
    best_F: torch.Tensor        # [1, V, D] device float32
    best_J: float
    best_S: torch.Tensor        # [V] CPU float32
    J_warm: float
    gn_iters: int
    accepted: int
    rollouts_used: int
    seq_calls: int
    ls_evals: int
    stop_reason: str
    trace: List[Tuple[int, float, float]] = field(default_factory=list)
    alpha_hist: List[float] = field(default_factory=list)
    step_norm_hist: List[float] = field(default_factory=list)
    delta_hist: List[float] = field(default_factory=list)
    rho_hist: List[float] = field(default_factory=list)
    hit_boundary_hist: List[bool] = field(default_factory=list)
    unconstrained_norm_hist: List[float] = field(default_factory=list)


# ── Exact constrained trust-region subproblem solver ───────────────────────────────────────────────────


def project_tr_domain(
    z: np.ndarray,
    u: np.ndarray,
    delta: float,
    domain: ActionDomain,
    bisect_iters: int = 60,
) -> np.ndarray:
    """Exact Euclidean projection onto K = {p in R^n : ||p||_2 <= delta and u + p in C}.

    Assumes u in C and delta >= 0. By exact Lagrangian duality for the single scalar ball
    constraint 0.5 * ||p||_2^2 <= 0.5 * delta^2, the unique projection satisfies:
        p(t) = Pi_C(u + t * z) - u,    t = 1 / (1 + nu) in [0, 1],
    where ||p(t)||_2 is continuous and monotonically non-decreasing in t with ||p(0)||_2 = 0.
    Bisecting t on [0, 1] achieves float64 machine precision (~1e-15) in <= 60 steps.
    """
    z_flat = np.asarray(z, dtype=np.float64).reshape(-1)
    u_flat = np.asarray(u, dtype=np.float64).reshape(-1)
    n = z_flat.shape[0]
    if delta <= 0.0:
        return np.zeros(n, dtype=np.float64)

    p1 = domain.project_numpy(u_flat + z_flat) - u_flat
    if float(np.linalg.norm(p1)) <= delta:
        return p1

    # Fast path: if pure ball projection lies inside C, it is exact with zero bisection
    z_norm = float(np.linalg.norm(z_flat))
    lo = 0.0
    p_lo = np.zeros(n, dtype=np.float64)
    if z_norm > delta:
        t0 = delta / z_norm
        p0 = domain.project_numpy(u_flat + t0 * z_flat) - u_flat
        p0_norm = float(np.linalg.norm(p0))
        if p0_norm <= delta:
            if p0_norm >= delta * (1.0 - 1e-15):
                return p0
            lo = t0
            p_lo = p0

    hi = 1.0
    for _ in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        p_mid = domain.project_numpy(u_flat + mid * z_flat) - u_flat
        if float(np.linalg.norm(p_mid)) <= delta:
            lo = mid
            p_lo = p_mid
        else:
            hi = mid
    return p_lo


def _solve_more_sorensen_ball(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    g_e: np.ndarray,
    delta: float,
    tol: float = 1e-13,
) -> np.ndarray:
    """Exact Moré-Sorensen solution of min_{||p||_2 <= delta} 0.5 p^T H p + g^T p for H >= 0.

    Solves the monotone secular equation psi(lam) = 1 / ||p(lam)||_2 - 1 / delta = 0 via
    safeguarded Newton iterations (Nocedal & Wright, eq. 4.39).
    """
    g_norm = float(np.linalg.norm(g_e))
    if g_norm <= 1e-15 or delta <= 0.0:
        return np.zeros_like(g_e)

    # Check whether the unconstrained minimum already fits inside B(0, delta)
    eig_max = float(eigvals[-1])
    zero_mask = eigvals <= max(1e-15 * eig_max, 1e-30)
    if not np.any(zero_mask & (np.abs(g_e) > 1e-15 * g_norm)):
        p_e_unc = np.where(zero_mask, 0.0, -g_e / np.where(zero_mask, 1.0, eigvals))
        if float(np.linalg.norm(p_e_unc)) <= delta:
            return eigvecs @ p_e_unc

    lam_lo = 0.0
    lam_hi = g_norm / delta  # guaranteed ||p(lam_hi)|| <= g_norm / lam_hi == delta
    lam = 0.5 * lam_hi

    for _ in range(60):
        denom = eigvals + lam
        p_e = -g_e / denom
        p_norm_sq = float(np.dot(p_e, p_e))
        p_norm = math.sqrt(p_norm_sq)
        if abs(p_norm - delta) <= tol * delta or (lam_hi - lam_lo) <= 1e-15 * max(1.0, lam_hi):
            return eigvecs @ p_e
        if p_norm > delta:
            lam_lo = lam
        else:
            lam_hi = lam
        q_norm_sq = float(np.sum((g_e * g_e) / (denom * denom * denom)))
        if q_norm_sq > 1e-30:
            lam_new = lam + (p_norm_sq / q_norm_sq) * ((p_norm - delta) / delta)
            if lam_lo < lam_new < lam_hi:
                lam = lam_new
                continue
        lam = 0.5 * (lam_lo + lam_hi)

    p_e = -g_e / (eigvals + lam)
    return eigvecs @ p_e


def solve_trust_region_qp(
    H: np.ndarray,
    g: np.ndarray,
    u: np.ndarray,
    delta: float,
    domain: ActionDomain,
    eigvals: Optional[np.ndarray] = None,
    eigvecs: Optional[np.ndarray] = None,
    max_iters: int = 250,
    tol: float = 1e-10,
    boundary_tol: float = 0.99,
) -> Tuple[np.ndarray, float, bool]:
    """Solve the exact constrained trust-region subproblem in CPU float64:

        p* = argmin_{||p||_2 <= delta, u + p in C}  0.5 * p^T H p + g^T p

    where H is symmetric positive semi-definite. Returns `(p_star, unconstrained_norm, hit_boundary)`:
      - `p_star`: exact minimizer satisfying KKT optimality to `< tol` (typically `< 1e-10`).
      - `unconstrained_norm`: `||-H^{-1} g||_2` (or minimum-norm safeguard if H is rank-deficient).
      - `hit_boundary`: `bool(||p_star||_2 >= boundary_tol * delta)`.

    Uses exact unconstrained & Moré-Sorensen fast paths when the action domain `C` does not bind,
    and otherwise Spectral Projected Gradient (alternating Barzilai-Borwein with exact closed-form
    1D quadratic line search) using the exact intersection projection `project_tr_domain`.
    """
    n = int(g.shape[0])
    H_sym = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
    g_flat = np.asarray(g, dtype=np.float64).reshape(n)
    u_flat = domain.project_numpy(np.asarray(u, dtype=np.float64).reshape(n))
    delta_val = max(float(delta), 0.0)

    g_norm = float(np.linalg.norm(g_flat))
    if g_norm <= 1e-15 or delta_val <= 0.0:
        return np.zeros(n, dtype=np.float64), 0.0, False

    if eigvals is None or eigvecs is None:
        eigvals, eigvecs = np.linalg.eigh(H_sym)
        eigvals = np.maximum(eigvals, 0.0)
    else:
        eigvals = np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0)
        eigvecs = np.asarray(eigvecs, dtype=np.float64)

    eig_max = float(eigvals[-1])
    eig_min = float(eigvals[0])
    g_e = eigvecs.T @ g_flat

    # Unconstrained GN step norm (exact -H^{-1}g when H is nonsingular; safe finite norm if singular)
    eig_floor = max(1e-12 * max(eig_max, 1.0), 1e-15)
    p_unc = -(eigvecs @ (g_e / np.maximum(eigvals, eig_floor)))
    p_unc_norm = float(np.linalg.norm(p_unc))

    # Fast path 1: unconstrained minimum is feasible in both B(0, delta) and C
    if eig_min > eig_floor or float(np.linalg.norm(H_sym @ p_unc + g_flat)) <= 1e-12 * g_norm:
        if p_unc_norm <= delta_val and domain.contains_numpy(u_flat + p_unc, tol=1e-12):
            p_star = project_tr_domain(p_unc, u_flat, delta_val, domain)
            p_norm = float(np.linalg.norm(p_star))
            return p_star, p_unc_norm, bool(p_norm >= boundary_tol * delta_val)

    # Fast path 2: exact Moré-Sorensen step on B(0, delta) already lies inside C
    p_ms = _solve_more_sorensen_ball(eigvals, eigvecs, g_e, delta_val)
    if domain.contains_numpy(u_flat + p_ms, tol=1e-12):
        p_star = project_tr_domain(p_ms, u_flat, delta_val, domain)
        p_norm = float(np.linalg.norm(p_star))
        return p_star, p_unc_norm, bool(p_norm >= boundary_tol * delta_val)

    # General case: domain C binds (alone or jointly with B(0, delta))
    def q_val(vec: np.ndarray) -> float:
        return float(0.5 * np.dot(vec, H_sym @ vec) + np.dot(g_flat, vec))

    # Warm-start from best feasible candidate among {0, Pi_K(p_ms), Pi_K(p_unc), Pi_K(p_cauchy)}
    gHg = float(np.dot(g_flat, H_sym @ g_flat))
    tau_c = (g_norm * g_norm / gHg) if gHg > 1e-30 else (delta_val / g_norm)
    candidates = [
        np.zeros(n, dtype=np.float64),
        project_tr_domain(p_ms, u_flat, delta_val, domain),
        project_tr_domain(p_unc, u_flat, delta_val, domain),
        project_tr_domain(-tau_c * g_flat, u_flat, delta_val, domain),
    ]
    p = candidates[0]
    best_q = 0.0
    for cand in candidates[1:]:
        qc = q_val(cand)
        if qc < best_q:
            p = cand
            best_q = qc

    L = max(eig_max, 1e-12)
    gamma_kkt = (1.0 / max(eig_max, 1.0)) if eig_max > 1e-12 else (delta_val / max(g_norm, 1e-12))
    alpha = (1.0 / eig_max) if eig_max > 1e-12 else (delta_val / g_norm)
    alpha_min = 1e-12 / max(L, 1.0)
    alpha_max = 1e12 / max(L, 1e-12)
    kkt_tol = tol * max(1.0, delta_val)

    for it in range(max_iters):
        grad = H_sym @ p + g_flat
        p_kkt = project_tr_domain(p - gamma_kkt * grad, u_flat, delta_val, domain)
        if float(np.linalg.norm(p_kkt - p)) <= kkt_tol:
            break

        p_trial = project_tr_domain(p - alpha * grad, u_flat, delta_val, domain)
        d = p_trial - p
        gd = float(np.dot(grad, d))
        if float(np.dot(d, d)) <= 1e-32 or gd >= 0.0:
            d = p_kkt - p
            gd = float(np.dot(grad, d))
            if float(np.dot(d, d)) <= kkt_tol * kkt_tol or gd >= 0.0:
                break

        Hd = H_sym @ d
        dHd = float(np.dot(d, Hd))
        t_star = 1.0 if dHd <= 1e-30 else min(1.0, -gd / dHd)
        s = t_star * d
        p = p + s
        y = t_star * Hd

        ss = float(np.dot(s, s))
        sy = float(np.dot(s, y))
        yy = float(np.dot(y, y))
        if sy > 1e-30 * ss:
            if it % 2 == 0:
                alpha = ss / sy
            else:
                alpha = sy / max(yy, 1e-30)
        else:
            alpha = alpha * 4.0
        alpha = min(max(alpha, alpha_min), alpha_max)

    # Exact final projection to eliminate any accumulated floating-point drift
    p = project_tr_domain(p, u_flat, delta_val, domain)
    if q_val(p) > 0.0:
        p = np.zeros(n, dtype=np.float64)
    p_norm = float(np.linalg.norm(p))
    return p, p_unc_norm, bool(p_norm >= boundary_tol * delta_val)


# ── Shared evaluation & initialization helpers ─────────────────────────────────────────────────────────


def _model_cost_batch(
    problem,
    X_cpu: torch.Tensor,
    F_opt: torch.Tensor,
    J_opt: torch.Tensor,
    eff_loss: str,
    obj: Optional[ray_gn.ShapedObjective],
) -> torch.Tensor:
    """Scalar objective matching the quadratic model (H_GN, g) used for Armijo / TR rho_k tests.

    - For eff_loss == "l1" (native or shaped L1) or cosine ShapedObjective (is_cosine=True),
      this is identically `J_opt`.
    - For eff_loss == "l2" with native L1 evaluation (`obj is None` or `not obj.is_cosine`),
      `accumulate_normal_equations(..., loss="l2")` linearizes `0.5 * J2_pw(F) + action_penalty(X)`.
      Evaluating `rho_k` and Armijo on that exact smooth objective keeps predicted and actual
      reductions on identical units while `best_J` / `trace` still report native `J_opt`.
    """
    if eff_loss == "l1" or (obj is not None and obj.is_cosine):
        return J_opt
    goal = obj.goal_phi if obj is not None else problem.score.goal
    w = obj.view_weights if obj is not None else problem.score.w
    pw = obj.pw if obj is not None else getattr(problem.score, "pw", None)
    diff_sq = (F_opt.float() - goal.to(F_opt.device)).square()
    if pw is not None:
        diff_sq = diff_sq * pw.to(F_opt.device)
    m_lat = (0.5 * diff_sq.mean(-1) * w.to(F_opt.device)).sum(-1).detach().float().cpu()
    if obj is not None:
        return m_lat + obj.action_penalty_cpu(X_cpu)
    return m_lat


def _init_point(
    problem,
    R: int,
    domain: ActionDomain,
    warm: Optional[torch.Tensor],
    obj: Optional[ray_gn.ShapedObjective],
    eff_loss: str,
) -> Tuple[torch.Tensor, torch.Tensor, float, float, torch.Tensor, float, int]:
    """Evaluate U_0 = 0 (and projected warm start if distinct) in 1 batch; pick strictly lower J."""
    u_zero = torch.zeros(R, 3, dtype=torch.float32)
    init_batch = [u_zero]
    has_distinct_warm = False
    if warm is not None:
        u_warm = domain.project_torch(warm.detach().float().cpu())
        if float((u_warm - u_zero).norm().item()) > 1e-6:
            init_batch.append(u_warm)
            has_distinct_warm = True
    X_init = torch.stack(init_batch, dim=0)
    F_init, J_init = ray_gn._eval_batch(problem, X_init, obj=obj)
    M_init = _model_cost_batch(problem, X_init, F_init, J_init, eff_loss, obj)

    J_clean = torch.where(torch.isfinite(J_init), J_init, torch.full_like(J_init, math.inf))
    best_i = int(J_clean.argmin().item())
    u_cur = X_init[best_i].clone()
    F_cur = F_init[best_i : best_i + 1]
    J_cur = float(J_clean[best_i].item())
    M_cur = float(M_init[best_i].item())
    if obj is not None:
        S_cur = obj.per_view_sims(F_cur)[0].detach().float().cpu()
    else:
        S_cur = problem.score.per_view_sims(F_cur)[0].detach().float().cpu()
    J_warm = float(J_clean[1].item()) if has_distinct_warm else float(J_clean[0].item())
    return u_cur, F_cur, J_cur, M_cur, S_cur, J_warm, len(X_init)


def _linearise_fd(
    problem,
    u_cur: torch.Tensor,
    F_cur: torch.Tensor,
    domain: ActionDomain,
    fd_step: float,
    fd_mode: str,
    eff_loss: str,
    delta_frac: float,
    delta_floor: float,
    goal_opt: torch.Tensor,
    w_opt: torch.Tensor,
    pw_opt: Optional[torch.Tensor],
    R_mat: Optional[np.ndarray],
    obj: Optional[ray_gn.ShapedObjective],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, Optional[str]]:
    """Run batched FD stencil at `u_cur` and assemble normal equations (H_gn, g_gn)."""
    n = int(u_cur.numel())
    X_stencil, denoms = ray_gn.build_fd_stencil(u_cur, domain, fd_step, fd_mode)
    F_stencil, _ = ray_gn._eval_batch(problem, X_stencil, obj=obj)
    n_evals = len(X_stencil)

    if not bool(torch.isfinite(F_stencil).all().item()):
        return None, None, n_evals, "nonfinite_stencil"

    H_gn, g_gn = ray_gn.accumulate_normal_equations(
        F_cur, F_stencil, denoms, goal_opt, w_opt,
        loss=eff_loss, fd_mode=fd_mode,
        delta_frac=delta_frac, delta_floor=delta_floor,
        patch_w=pw_opt,
    )
    del F_stencil
    if R_mat is not None:
        u_flat = u_cur.numpy().astype(np.float64).reshape(n)
        H_gn = H_gn + R_mat
        g_gn = g_gn + (R_mat @ u_flat)
    if not (np.all(np.isfinite(H_gn)) and np.all(np.isfinite(g_gn))):
        return None, None, n_evals, "nonfinite_normal_eq"
    if float(np.linalg.norm(g_gn)) <= 1e-15:
        return None, None, n_evals, "zero_grad"
    return H_gn, g_gn, n_evals, None


def _sims_of(problem, F_one: torch.Tensor, obj: Optional[ray_gn.ShapedObjective]) -> torch.Tensor:
    if obj is not None:
        return obj.per_view_sims(F_one)[0].detach().float().cpu()
    return problem.score.per_view_sims(F_one)[0].detach().float().cpu()


# ── Algorithm 1: Gauss-Newton + Standard Sequential Armijo Backtracking ────────────────────────────────


def gn_ls_backtrack_optimize(
    problem,
    R: int,
    domain: ActionDomain,
    cfg: GNBacktrackConfig,
    warm: Optional[torch.Tensor] = None,
    rollout_getter: Optional[Callable[[], int]] = None,
    t0: Optional[float] = None,
    obj: Optional[ray_gn.ShapedObjective] = None,
) -> ClassicalGNResult:
    """Gauss-Newton with standard sequential Armijo backtracking line search (alpha <= 1)."""
    t_start = time.time() if t0 is None else t0
    n = 3 * R
    n_stencil = 2 * n if cfg.fd_mode == "central" else n
    R_mat = obj.reg_matrix(R) if obj is not None else None
    goal_opt = obj.goal_phi if obj is not None else problem.score.goal
    w_opt = obj.view_weights if obj is not None else problem.score.w
    pw_opt = obj.pw if obj is not None else getattr(problem.score, "pw", None)
    eff_loss = "l2" if (obj is not None and obj.is_cosine) else cfg.loss

    u_cur, F_cur, J_cur, M_cur, S_cur, J_warm, n_init = _init_point(
        problem, R, domain, warm, obj, eff_loss
    )
    rollouts_used = n_init
    seq_calls = 1
    ls_evals = 0

    def total_rollouts() -> int:
        return rollout_getter() if rollout_getter is not None else rollouts_used

    trace: List[Tuple[int, float, float]] = [(total_rollouts(), J_cur, round(time.time() - t_start, 3))]
    alpha_hist: List[float] = []
    step_norm_hist: List[float] = []

    if not math.isfinite(J_cur) or cfg.max_iters == 0:
        return ClassicalGNResult(
            best_X=u_cur, best_F=F_cur, best_J=J_cur, best_S=S_cur,
            J_warm=J_warm, gn_iters=0, accepted=0,
            rollouts_used=rollouts_used, seq_calls=seq_calls, ls_evals=0,
            stop_reason="nonfinite_init" if not math.isfinite(J_cur) else "zero_iters",
            trace=trace,
        )

    gn_iters = 0
    accepted = 0
    stop_reason = "max_iters"

    for _ in range(cfg.max_iters):
        if rollouts_used + n_stencil + 1 > cfg.max_rollouts:
            stop_reason = "max_rollouts"
            break

        H_gn, g_gn, n_st, err_reason = _linearise_fd(
            problem, u_cur, F_cur, domain, cfg.fd_step, cfg.fd_mode, eff_loss,
            cfg.delta_frac, cfg.delta_floor, goal_opt, w_opt, pw_opt, R_mat, obj,
        )
        rollouts_used += n_st
        seq_calls += 1
        gn_iters += 1
        if err_reason is not None or H_gn is None or g_gn is None:
            stop_reason = err_reason or "nonfinite_normal_eq"
            break

        eigvals, eigvecs = np.linalg.eigh(H_gn)
        eigvals = np.maximum(eigvals, 0.0)
        eig_max = max(float(eigvals[-1]), 1e-12)
        eig_mean = max(float(eigvals.mean()), 1e-12)
        # Small fixed relative LM safeguard; raises automatically when H is singular/rank-deficient
        if float(eigvals[0]) <= 1e-10 * eig_max:
            lam = max(cfg.lam_rel * eig_mean, cfg.lam_rel * eig_max, 1e-12)
        else:
            lam = max(cfg.lam_rel * eig_mean, 1e-8 * eig_max, 1e-12)

        u_flat = u_cur.numpy().astype(np.float64).reshape(n)
        d_k = ray_gn.solve_constrained_lm(
            H_gn, g_gn, u_flat, lam, domain,
            eigvals=eigvals, eigvecs=eigvecs,
            max_iters=cfg.qp_max_iters, tol=cfg.qp_tol,
        )
        u_full = domain.project_numpy(u_flat + d_k)
        full_step = u_full - u_flat
        if float(np.linalg.norm(full_step)) < cfg.step_tol_m:
            stop_reason = "step_tol"
            break
        directional_deriv = float(np.dot(g_gn, full_step))

        step_accepted = False
        hit_budget = False
        for alpha in cfg.backtrack_alphas:
            if rollouts_used + 1 > cfg.max_rollouts:
                hit_budget = True
                break
            u_try_np = domain.project_numpy(u_flat + float(alpha) * d_k)
            step_norm = float(np.linalg.norm(u_try_np - u_flat))
            if step_norm < cfg.step_tol_m:
                continue

            X_try = torch.from_numpy(u_try_np.astype(np.float32).reshape(1, R, 3))
            F_try, J_try_t = ray_gn._eval_batch(problem, X_try, obj=obj)
            M_try_t = _model_cost_batch(problem, X_try, F_try, J_try_t, eff_loss, obj)
            rollouts_used += 1
            seq_calls += 1
            ls_evals += 1

            J_try = float(J_try_t[0].item())
            M_try = float(M_try_t[0].item())
            if not (math.isfinite(J_try) and math.isfinite(M_try)):
                continue

            if directional_deriv < 0.0:
                armijo_ok = (M_try <= M_cur + cfg.c1 * float(alpha) * directional_deriv) and (M_try < M_cur)
            else:
                armijo_ok = M_try < M_cur

            if armijo_ok:
                u_cur = X_try[0].clone()
                F_cur = F_try
                J_cur = J_try
                M_cur = M_try
                S_cur = _sims_of(problem, F_cur, obj)
                accepted += 1
                alpha_hist.append(float(alpha))
                step_norm_hist.append(step_norm)
                trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
                step_accepted = True
                break

        if not step_accepted:
            trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
            stop_reason = "max_rollouts" if hit_budget else "line_search_failed"
            break

    return ClassicalGNResult(
        best_X=u_cur,
        best_F=F_cur,
        best_J=J_cur,
        best_S=S_cur,
        J_warm=J_warm,
        gn_iters=gn_iters,
        accepted=accepted,
        rollouts_used=rollouts_used,
        seq_calls=seq_calls,
        ls_evals=ls_evals,
        stop_reason=stop_reason,
        trace=trace,
        alpha_hist=alpha_hist,
        step_norm_hist=step_norm_hist,
    )


# ── Algorithm 2: Gauss-Newton + Sequential Extrapolating/Backtracking Line Search ──────────────────────


def gn_ls_seq_optimize(
    problem,
    R: int,
    domain: ActionDomain,
    cfg: GNSeqLSConfig,
    warm: Optional[torch.Tensor] = None,
    rollout_getter: Optional[Callable[[], int]] = None,
    t0: Optional[float] = None,
    obj: Optional[ray_gn.ShapedObjective] = None,
) -> ClassicalGNResult:
    """Gauss-Newton with sequential extrapolating/backtracking line search (1 candidate/call).

    Algorithmic twin of Ray-GN: identical FD Jacobian and constrained LM direction `d_k`,
    evaluating alpha = 1.0 first, then sweeping forward sequentially over `extrap_alphas`
    (2, 4, 8, 16) with early bracket-and-stop when J stops improving or projection saturates,
    or backtracking sequentially over (0.25, 0.125) and growing damping 10x on rejection.
    """
    t_start = time.time() if t0 is None else t0
    n = 3 * R
    n_stencil = 2 * n if cfg.fd_mode == "central" else n
    R_mat = obj.reg_matrix(R) if obj is not None else None
    goal_opt = obj.goal_phi if obj is not None else problem.score.goal
    w_opt = obj.view_weights if obj is not None else problem.score.w
    pw_opt = obj.pw if obj is not None else getattr(problem.score, "pw", None)
    eff_loss = "l2" if (obj is not None and obj.is_cosine) else cfg.loss

    u_cur, F_cur, J_cur, _M_cur, S_cur, J_warm, n_init = _init_point(
        problem, R, domain, warm, obj, eff_loss
    )
    rollouts_used = n_init
    seq_calls = 1
    ls_evals = 0

    def total_rollouts() -> int:
        return rollout_getter() if rollout_getter is not None else rollouts_used

    trace: List[Tuple[int, float, float]] = [(total_rollouts(), J_cur, round(time.time() - t_start, 3))]
    alpha_hist: List[float] = []
    step_norm_hist: List[float] = []

    if not math.isfinite(J_cur) or cfg.max_iters == 0:
        return ClassicalGNResult(
            best_X=u_cur, best_F=F_cur, best_J=J_cur, best_S=S_cur,
            J_warm=J_warm, gn_iters=0, accepted=0,
            rollouts_used=rollouts_used, seq_calls=seq_calls, ls_evals=0,
            stop_reason="nonfinite_init" if not math.isfinite(J_cur) else "zero_iters",
            trace=trace,
        )

    def _eval_one(u_np: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, float]:
        nonlocal rollouts_used, seq_calls, ls_evals
        X_one = torch.from_numpy(u_np.astype(np.float32).reshape(1, R, 3))
        F_one, J_one_t = ray_gn._eval_batch(problem, X_one, obj=obj)
        rollouts_used += 1
        seq_calls += 1
        ls_evals += 1
        return X_one[0], F_one, float(J_one_t[0].item())

    gn_iters = 0
    accepted = 0
    lam: Optional[float] = None
    lam_min = 1e-12
    lam_max = 1e6
    H_gn: Optional[np.ndarray] = None
    g_gn: Optional[np.ndarray] = None
    eigvals: Optional[np.ndarray] = None
    eigvecs: Optional[np.ndarray] = None
    need_linearise = True
    reject_retries = 0
    stop_reason = "max_iters"

    while True:
        if need_linearise:
            if gn_iters >= cfg.max_iters:
                stop_reason = "max_iters"
                break
            if rollouts_used + n_stencil + 1 > cfg.max_rollouts:
                stop_reason = "max_rollouts"
                break

            H_gn, g_gn, n_st, err_reason = _linearise_fd(
                problem, u_cur, F_cur, domain, cfg.fd_step, cfg.fd_mode, eff_loss,
                cfg.delta_frac, cfg.delta_floor, goal_opt, w_opt, pw_opt, R_mat, obj,
            )
            rollouts_used += n_st
            seq_calls += 1
            gn_iters += 1
            if err_reason is not None or H_gn is None or g_gn is None:
                stop_reason = err_reason or "nonfinite_normal_eq"
                break

            eigvals, eigvecs = np.linalg.eigh(H_gn)
            eigvals = np.maximum(eigvals, 0.0)
            eig_max = max(float(eigvals[-1]), 1e-12)
            eig_mean = max(float(eigvals.mean()), 1e-12)
            lam_min = max(1e-8 * eig_max, 1e-12)
            lam_max = max(1e6 * eig_max, 1e6)
            if lam is None:
                lam = min(max(cfg.lambda_init_rel * eig_mean, lam_min), lam_max)
            else:
                lam = min(max(lam, lam_min), lam_max)

            need_linearise = False
            reject_retries = 0

        if rollouts_used + 1 > cfg.max_rollouts:
            stop_reason = "max_rollouts"
            break

        assert H_gn is not None and g_gn is not None and lam is not None
        u_flat = u_cur.numpy().astype(np.float64).reshape(n)
        d_k = ray_gn.solve_constrained_lm(
            H_gn, g_gn, u_flat, lam, domain,
            eigvals=eigvals, eigvecs=eigvecs,
            max_iters=cfg.qp_max_iters, tol=cfg.qp_tol,
        )
        u_1 = domain.project_numpy(u_flat + d_k)
        if float(np.linalg.norm(u_1 - u_flat)) < cfg.step_tol_m:
            stop_reason = "step_tol"
            break

        # 1. Always evaluate alpha = 1.0 first (single forward call)
        X_1, F_1, J_1 = _eval_one(u_1)

        if math.isfinite(J_1) and J_1 < J_cur:
            # 2. Sweep forward sequentially alpha = 2, 4, 8, 16 with bracket-and-stop
            best_u_np, best_X, best_F, best_J, best_alpha = u_1, X_1, F_1, J_1, 1.0
            prev_u_np, prev_J = u_1, J_1
            for alpha in cfg.extrap_alphas:
                if rollouts_used + 1 > cfg.max_rollouts:
                    break
                u_next = domain.project_numpy(u_flat + float(alpha) * d_k)
                if float(np.linalg.norm(u_next - prev_u_np)) < cfg.sat_tol_m:
                    break
                X_next, F_next, J_next = _eval_one(u_next)
                if math.isfinite(J_next) and J_next < prev_J:
                    best_u_np, best_X, best_F, best_J, best_alpha = u_next, X_next, F_next, J_next, float(alpha)
                    prev_u_np, prev_J = u_next, J_next
                else:
                    break

            u_cur = best_X.clone()
            F_cur = best_F
            J_cur = best_J
            S_cur = _sims_of(problem, F_cur, obj)
            accepted += 1
            alpha_hist.append(best_alpha)
            step_norm_hist.append(float(np.linalg.norm(best_u_np - u_flat)))
            if best_alpha > 1.0:
                lam = min(max(lam * 0.5, lam_min), lam_max)
            need_linearise = True
            trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
        else:
            # 3. alpha = 1.0 failed: backtrack sequentially over (0.25, 0.125)
            bt_accepted = False
            hit_budget = False
            for alpha in cfg.backtrack_alphas:
                if rollouts_used + 1 > cfg.max_rollouts:
                    hit_budget = True
                    break
                u_bt = domain.project_numpy(u_flat + float(alpha) * d_k)
                step_norm = float(np.linalg.norm(u_bt - u_flat))
                if step_norm < cfg.step_tol_m:
                    continue
                X_bt, F_bt, J_bt = _eval_one(u_bt)
                if math.isfinite(J_bt) and J_bt < J_cur:
                    u_cur = X_bt.clone()
                    F_cur = F_bt
                    J_cur = J_bt
                    S_cur = _sims_of(problem, F_cur, obj)
                    accepted += 1
                    alpha_hist.append(float(alpha))
                    step_norm_hist.append(step_norm)
                    lam = min(max(lam * 2.0, lam_min), lam_max)
                    need_linearise = True
                    bt_accepted = True
                    trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
                    break

            if not bt_accepted:
                trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
                if hit_budget:
                    stop_reason = "max_rollouts"
                    break
                reject_retries += 1
                if reject_retries > cfg.max_reject_retries or lam >= lam_max * 0.5:
                    stop_reason = "rejected"
                    break
                lam = min(lam * cfg.reject_lam_mult, lam_max)

    return ClassicalGNResult(
        best_X=u_cur,
        best_F=F_cur,
        best_J=J_cur,
        best_S=S_cur,
        J_warm=J_warm,
        gn_iters=gn_iters,
        accepted=accepted,
        rollouts_used=rollouts_used,
        seq_calls=seq_calls,
        ls_evals=ls_evals,
        stop_reason=stop_reason,
        trace=trace,
        alpha_hist=alpha_hist,
        step_norm_hist=step_norm_hist,
    )


# ── Algorithm 3: Textbook Trust-Region Gauss-Newton (Nocedal & Wright, Algorithm 4.1) ──────────────────


def gn_tr_optimize(
    problem,
    R: int,
    domain: ActionDomain,
    cfg: GNTRConfig,
    warm: Optional[torch.Tensor] = None,
    rollout_getter: Optional[Callable[[], int]] = None,
    t0: Optional[float] = None,
    obj: Optional[ray_gn.ShapedObjective] = None,
) -> ClassicalGNResult:
    """Textbook Trust-Region Gauss-Newton (Nocedal & Wright, Algorithm 4.1)."""
    t_start = time.time() if t0 is None else t0
    n = 3 * R
    n_stencil = 2 * n if cfg.fd_mode == "central" else n
    R_mat = obj.reg_matrix(R) if obj is not None else None
    goal_opt = obj.goal_phi if obj is not None else problem.score.goal
    w_opt = obj.view_weights if obj is not None else problem.score.w
    pw_opt = obj.pw if obj is not None else getattr(problem.score, "pw", None)
    eff_loss = "l2" if (obj is not None and obj.is_cosine) else cfg.loss

    u_cur, F_cur, J_cur, M_cur, S_cur, J_warm, n_init = _init_point(
        problem, R, domain, warm, obj, eff_loss
    )
    rollouts_used = n_init
    seq_calls = 1
    ls_evals = 0

    def total_rollouts() -> int:
        return rollout_getter() if rollout_getter is not None else rollouts_used

    trace: List[Tuple[int, float, float]] = [(total_rollouts(), J_cur, round(time.time() - t_start, 3))]
    step_norm_hist: List[float] = []
    delta_hist: List[float] = []
    rho_hist: List[float] = []
    hit_boundary_hist: List[bool] = []
    unconstrained_norm_hist: List[float] = []

    if not math.isfinite(J_cur) or cfg.max_iters == 0:
        return ClassicalGNResult(
            best_X=u_cur, best_F=F_cur, best_J=J_cur, best_S=S_cur,
            J_warm=J_warm, gn_iters=0, accepted=0,
            rollouts_used=rollouts_used, seq_calls=seq_calls, ls_evals=0,
            stop_reason="nonfinite_init" if not math.isfinite(J_cur) else "zero_iters",
            trace=trace,
        )

    delta_max = float(domain.radius) if cfg.delta_max is None else float(cfg.delta_max)
    delta = min(float(cfg.delta_0), delta_max)

    gn_iters = 0
    accepted = 0
    H_gn: Optional[np.ndarray] = None
    g_gn: Optional[np.ndarray] = None
    eigvals: Optional[np.ndarray] = None
    eigvecs: Optional[np.ndarray] = None
    need_linearise = True
    stop_reason = "max_iters"

    while True:
        if delta < cfg.delta_min:
            stop_reason = "delta_min"
            break

        if need_linearise:
            if gn_iters >= cfg.max_iters:
                stop_reason = "max_iters"
                break
            if rollouts_used + n_stencil + 1 > cfg.max_rollouts:
                stop_reason = "max_rollouts"
                break

            H_gn, g_gn, n_st, err_reason = _linearise_fd(
                problem, u_cur, F_cur, domain, cfg.fd_step, cfg.fd_mode, eff_loss,
                cfg.delta_frac, cfg.delta_floor, goal_opt, w_opt, pw_opt, R_mat, obj,
            )
            rollouts_used += n_st
            seq_calls += 1
            gn_iters += 1
            if err_reason is not None or H_gn is None or g_gn is None:
                stop_reason = err_reason or "nonfinite_normal_eq"
                break

            eigvals, eigvecs = np.linalg.eigh(H_gn)
            eigvals = np.maximum(eigvals, 0.0)
            need_linearise = False

        if rollouts_used + 1 > cfg.max_rollouts:
            stop_reason = "max_rollouts"
            break

        assert H_gn is not None and g_gn is not None
        u_flat = u_cur.numpy().astype(np.float64).reshape(n)
        p_k, p_unc_norm, hit_boundary = solve_trust_region_qp(
            H_gn, g_gn, u_flat, delta, domain,
            eigvals=eigvals, eigvecs=eigvecs,
            max_iters=cfg.tr_max_iters, tol=cfg.tr_tol,
            boundary_tol=cfg.boundary_tol,
        )
        p_norm = float(np.linalg.norm(p_k))
        pred_red = -float(np.dot(g_gn, p_k) + 0.5 * np.dot(p_k, H_gn @ p_k))

        if p_norm < cfg.step_tol_m:
            stop_reason = "step_tol"
            break
        if pred_red <= 0.0:
            stop_reason = "stationary"
            break

        # Evaluate single trust-region trial step U_k + p_k
        u_try_np = domain.project_numpy(u_flat + p_k)
        X_try = torch.from_numpy(u_try_np.astype(np.float32).reshape(1, R, 3))
        F_try, J_try_t = ray_gn._eval_batch(problem, X_try, obj=obj)
        M_try_t = _model_cost_batch(problem, X_try, F_try, J_try_t, eff_loss, obj)
        rollouts_used += 1
        seq_calls += 1
        ls_evals += 1

        J_try = float(J_try_t[0].item())
        M_try = float(M_try_t[0].item())
        if math.isfinite(J_try) and math.isfinite(M_try):
            act_red = M_cur - M_try
            rho_k = act_red / max(pred_red, 1e-12)
        else:
            rho_k = -math.inf

        # Log TR diagnostics for every trial step
        delta_hist.append(float(delta))
        rho_hist.append(float(rho_k) if math.isfinite(rho_k) else -1e9)
        hit_boundary_hist.append(bool(hit_boundary))
        unconstrained_norm_hist.append(float(p_unc_norm))
        step_norm_hist.append(p_norm)

        # Classic Nocedal & Wright Algorithm 4.1 radius update
        if rho_k < cfg.shrink_thresh:
            delta_next = 0.25 * min(p_norm, delta)
        elif rho_k > cfg.grow_thresh and hit_boundary:
            delta_next = min(2.0 * delta, delta_max)
        else:
            delta_next = delta

        # Accept iff rho_k > eta and strict decrease in model cost
        if rho_k > cfg.eta and math.isfinite(J_try) and M_try < M_cur:
            u_cur = X_try[0].clone()
            F_cur = F_try
            J_cur = J_try
            M_cur = M_try
            S_cur = _sims_of(problem, F_cur, obj)
            accepted += 1
            delta = delta_next
            need_linearise = True
            trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
        else:
            # Rejected: keep cached Jacobian at u_cur and strictly shrink trust region
            delta = min(delta_next, 0.25 * min(p_norm, delta))
            trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
            if delta < cfg.delta_min:
                stop_reason = "delta_min"
                break

    return ClassicalGNResult(
        best_X=u_cur,
        best_F=F_cur,
        best_J=J_cur,
        best_S=S_cur,
        J_warm=J_warm,
        gn_iters=gn_iters,
        accepted=accepted,
        rollouts_used=rollouts_used,
        seq_calls=seq_calls,
        ls_evals=ls_evals,
        stop_reason=stop_reason,
        trace=trace,
        step_norm_hist=step_norm_hist,
        delta_hist=delta_hist,
        rho_hist=rho_hist,
        hit_boundary_hist=hit_boundary_hist,
        unconstrained_norm_hist=unconstrained_norm_hist,
    )


# ── Planner entrypoints (matching planners/planners.py PLANNERS convention) ────────────────────────────


def _bt_config(default_iters: int) -> GNBacktrackConfig:
    return GNBacktrackConfig(
        loss=os.environ.get("PLAN_LOSS", "l1"),
        fd_mode=os.environ.get("PLAN_FD_MODE", "central"),
        fd_step=core.env("PLAN_FD_STEP", 0.02),
        max_iters=core.env("PLAN_GN_ITERS", default_iters),
        max_rollouts=core.env("PLAN_MAX_ROLLOUTS", 250),
        lam_rel=core.env("PLAN_GN_BT_LAM_REL", 1e-4),
        c1=core.env("PLAN_GN_C1", 1e-4),
        step_tol_m=core.env("PLAN_STEP_TOL", 5e-4),
    )


def _seq_config(default_iters: int) -> GNSeqLSConfig:
    return GNSeqLSConfig(
        loss=os.environ.get("PLAN_LOSS", "l1"),
        fd_mode=os.environ.get("PLAN_FD_MODE", "central"),
        fd_step=core.env("PLAN_FD_STEP", 0.02),
        max_iters=core.env("PLAN_GN_ITERS", default_iters),
        max_rollouts=core.env("PLAN_MAX_ROLLOUTS", 250),
        lambda_init_rel=core.env("PLAN_GN_LAMBDA_REL", 1e-3),
        step_tol_m=core.env("PLAN_STEP_TOL", 5e-4),
    )


def _tr_config(default_iters: int) -> GNTRConfig:
    dmax_env = os.environ.get("PLAN_TR_DELTA_MAX", "").strip()
    delta_max = float(dmax_env) if dmax_env else None
    return GNTRConfig(
        loss=os.environ.get("PLAN_LOSS", "l1"),
        fd_mode=os.environ.get("PLAN_FD_MODE", "central"),
        fd_step=core.env("PLAN_FD_STEP", 0.02),
        max_iters=core.env("PLAN_GN_ITERS", default_iters),
        max_rollouts=core.env("PLAN_MAX_ROLLOUTS", 250),
        delta_0=core.env("PLAN_TR_DELTA0", 0.05),
        delta_max=delta_max,
        delta_min=core.env("PLAN_TR_DELTA_MIN", 1e-4),
        eta=core.env("PLAN_TR_ETA", 0.05),
        step_tol_m=core.env("PLAN_STEP_TOL", 5e-4),
    )


def _resolve_horizon_and_warm(problem, x0: Optional[torch.Tensor]) -> Tuple[int, Optional[torch.Tensor]]:
    if x0 is None:
        return int(getattr(problem, "R", 1)), None
    return int(len(x0)), x0.detach().float().cpu()


def plan_gn_ls_backtrack(
    problem,
    x0: Optional[torch.Tensor] = None,
    cfg: Optional[GNBacktrackConfig] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Newton + standard sequential Armijo backtracking line search.

    Compatible with both `planners.PLANNERS` (`plan(problem, x0) -> (x, sims)`) and direct
    `plan_gn_ls_backtrack(problem, cfg=...)` calls.
    """
    if cfg is None and isinstance(x0, GNBacktrackConfig):
        cfg, x0 = x0, None
    R, warm = _resolve_horizon_and_warm(problem, x0)
    domain = problem.domain
    use_cfg = _bt_config(default_iters=6 if R == 1 else 4) if cfg is None else cfg
    obj, obj_meta = ray_gn._build_shaped_objective(problem)
    res = gn_ls_backtrack_optimize(
        problem, R, domain, use_cfg, warm=warm,
        rollout_getter=lambda: core.ROLLOUTS, obj=obj,
    )
    core.EXTRA.update(
        J_warm=res.J_warm,
        J_best=res.best_J,
        gn_iters=res.gn_iters,
        accepted=res.accepted,
        ls_evals=res.ls_evals,
        seq_calls=res.seq_calls,
        fd_step=use_cfg.fd_step,
        fd_mode=use_cfg.fd_mode,
        loss=use_cfg.loss,
        domain=domain.label(),
        stop_reason=res.stop_reason,
        alphas=res.alpha_hist,
        alpha_hist=res.alpha_hist,
        step_norm_hist=res.step_norm_hist,
        trace=res.trace,
        **obj_meta,
    )
    return res.best_X, res.best_S


def plan_gn_ls_seq(
    problem,
    x0: Optional[torch.Tensor] = None,
    cfg: Optional[GNSeqLSConfig] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Newton + sequential extrapolating/backtracking line search (Ray-GN sequential twin).

    Compatible with both `planners.PLANNERS` (`plan(problem, x0) -> (x, sims)`) and direct
    `plan_gn_ls_seq(problem, cfg=...)` calls.
    """
    if cfg is None and isinstance(x0, GNSeqLSConfig):
        cfg, x0 = x0, None
    R, warm = _resolve_horizon_and_warm(problem, x0)
    domain = problem.domain
    use_cfg = _seq_config(default_iters=6 if R == 1 else 4) if cfg is None else cfg
    obj, obj_meta = ray_gn._build_shaped_objective(problem)
    res = gn_ls_seq_optimize(
        problem, R, domain, use_cfg, warm=warm,
        rollout_getter=lambda: core.ROLLOUTS, obj=obj,
    )
    core.EXTRA.update(
        J_warm=res.J_warm,
        J_best=res.best_J,
        gn_iters=res.gn_iters,
        accepted=res.accepted,
        ls_evals=res.ls_evals,
        seq_calls=res.seq_calls,
        fd_step=use_cfg.fd_step,
        fd_mode=use_cfg.fd_mode,
        loss=use_cfg.loss,
        domain=domain.label(),
        stop_reason=res.stop_reason,
        alphas=res.alpha_hist,
        alpha_hist=res.alpha_hist,
        step_norm_hist=res.step_norm_hist,
        trace=res.trace,
        **obj_meta,
    )
    return res.best_X, res.best_S


def plan_gn_tr(
    problem,
    x0: Optional[torch.Tensor] = None,
    cfg: Optional[GNTRConfig] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Textbook Trust-Region Gauss-Newton (Nocedal & Wright, Algorithm 4.1).

    Compatible with both `planners.PLANNERS` (`plan(problem, x0) -> (x, sims)`) and direct
    `plan_gn_tr(problem, cfg=...)` calls.
    """
    if cfg is None and isinstance(x0, GNTRConfig):
        cfg, x0 = x0, None
    R, warm = _resolve_horizon_and_warm(problem, x0)
    domain = problem.domain
    use_cfg = _tr_config(default_iters=6 if R == 1 else 4) if cfg is None else cfg
    obj, obj_meta = ray_gn._build_shaped_objective(problem)
    res = gn_tr_optimize(
        problem, R, domain, use_cfg, warm=warm,
        rollout_getter=lambda: core.ROLLOUTS, obj=obj,
    )
    hit_frac = (
        float(sum(res.hit_boundary_hist)) / float(len(res.hit_boundary_hist))
        if res.hit_boundary_hist
        else 0.0
    )
    core.EXTRA.update(
        J_warm=res.J_warm,
        J_best=res.best_J,
        gn_iters=res.gn_iters,
        accepted=res.accepted,
        ls_evals=res.ls_evals,
        seq_calls=res.seq_calls,
        fd_step=use_cfg.fd_step,
        fd_mode=use_cfg.fd_mode,
        loss=use_cfg.loss,
        domain=domain.label(),
        stop_reason=res.stop_reason,
        tr_delta0=use_cfg.delta_0,
        tr_eta=use_cfg.eta,
        delta_hist=res.delta_hist,
        rho_hist=res.rho_hist,
        hit_boundary_hist=res.hit_boundary_hist,
        hit_boundary_frac=hit_frac,
        unconstrained_norm_hist=res.unconstrained_norm_hist,
        step_norm_hist=res.step_norm_hist,
        trace=res.trace,
        **obj_meta,
    )
    return res.best_X, res.best_S
