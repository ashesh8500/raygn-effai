"""Ray-GN and the planners built on it: finite-difference Gauss-Newton with a sweep of step lengths, and hybrids with
a sampled proposal. Each planner is plan(problem, x0) -> (x, sims), see core.py.

All planners here optimize translation plans U in R^{R x 3} (n = 3R variables, working identically
for R = 1 (3D) and R = 5 (15D) without active-set enumeration) over the convex per-step domain C
of the call (core.action_domain):

    C = [-b, b]^3 per step                 (box; the clipped embodiment 2, or PLAN_BOX = b > 0)
    C = {v in R^3 : ||v||_2 <= r_max}      (L2 ball; the unclipped embodiment 3, or PLAN_BOX=0)

Every planner selects and accepts plans strictly under the native RoboJEPA view-weighted L1 cost

    J(U) = sum_{v=1}^V (w_v / D_v) sum_{k=1}^{D_v} |F_{v,k}(U) - G_{v,k}|.

Planners:
    gn_fd      Finite-difference damped Gauss-Newton / Levenberg-Marquardt (IRLS L1 or L2).
    cem_gn     Coarse in-domain proposal (with optional mini-CEM rounds) + diverse top-M GN refinement.
    cem_lbfgs  Coarse in-domain proposal -> top-K elites refined by L-BFGS shooting (shooting.py).
    cem_box    Scale-calibrated, budget-matched CEM respecting the per-step box or L2 ball domain.
    h_gn       Coarse-to-fine switch between a sampled proposal and Gauss-Newton.

Environment variables:
    PLAN_LOSS            l1 (default for gn_fd/cem_gn) or l2 (default for cem_lbfgs)
    PLAN_FD_MODE         central (2*3H rollouts/iter, default) or forward (3H rollouts/iter)
    PLAN_FD_STEP         finite-difference half-width in meters (default 0.02)
    PLAN_GN_ITERS        max GN linearizations (gn_fd: 6 for H=1 / 4 for H=5; cem_gn: 4 / 3)
    PLAN_GN_ALPHAS       the step lengths swept along each GN step (default 0.25,1,2,4,8,16)
    PLAN_MAX_ROLLOUTS    hard rollout cap per planning call (default 250 for gn_fd/cem_gn)
    PLAN_GN_LAMBDA_REL   initial LM damping relative to mean(diag(H_GN)) (default 1e-3)
    PLAN_STEP_TOL        minimum trial step norm in meters (default 5e-4 = 0.5 mm)
    PLAN_PROPOSAL_N      random trajectories per proposal round (default 64)
    PLAN_PROPOSAL_ITERS  proposal rounds; 1 = one-shot, >=2 = mini-CEM with top-8 elites (default 1)
    PLAN_TOP_M           number of diverse elites refined by GN in cem_gn (default 1)
    PLAN_K               elites passed to L-BFGS in cem_lbfgs (default 4)
    PLAN_CEM_ITERS, PLAN_CEM_SAMPLES, PLAN_CEM_ELITES
                         cem_box (default the client's cem_steps, samples x num_batches, cutoff)
    PLAN_COST_MODE, PLAN_REG_U, PLAN_REG_SMOOTH, PLAN_REG_CURV
                         the shaped cost the planners descend (ShapedObjective; default native J, no penalties)
    PLAN_H_TAU, PLAN_H_REL, PLAN_H_MIN_COARSE, PLAN_COARSE_R, PLAN_COARSE_VW, PLAN_FINE_R, PLAN_FINE_ITERS, ...
                         h_gn (see plan_h_gn)
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import math
import os
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

if __package__:
    from . import core, shooting
else:
    import core
    import shooting

ActionDomain = core.ActionDomain


# ── Configurations and results ─────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GNConfig:
    """Configuration for finite-difference damped Gauss-Newton / Levenberg-Marquardt."""

    loss: str = "l1"
    fd_mode: str = "central"
    fd_step: float = 0.02
    max_iters: int = 6
    max_rollouts: int = 250
    delta_frac: float = 0.1
    delta_floor: float = 1e-8
    lambda_init_rel: float = 1e-3
    damping_multipliers: Tuple[float, ...] = (0.25, 1.0, 4.0, 16.0)
    step_alphas: Tuple[float, ...] = (0.25, 1.0, 2.0, 4.0, 8.0, 16.0)
    step_tol_m: float = 5e-4
    qp_max_iters: int = 80
    qp_tol: float = 1e-10
    max_reject_retries: int = 2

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
        if not self.step_alphas or any(not (math.isfinite(a) and a > 0.0) for a in self.step_alphas):
            raise ValueError(f"step_alphas must be non-empty positive finite floats, got {self.step_alphas}")


@dataclass(frozen=True)
class ProposalConfig:
    """Configuration for the coarse in-domain proposal (one-shot or mini-CEM)."""

    proposal_n: int = 64
    proposal_iters: int = 1
    proposal_elites: int = 8
    top_m: int = 1
    init_std: float = 0.3
    diverse_min_dist: float = 1e-3

    def __post_init__(self) -> None:
        if self.proposal_n < 1 or self.proposal_iters < 1 or self.proposal_elites < 1 or self.top_m < 1:
            raise ValueError("proposal_n, proposal_iters, proposal_elites, and top_m must be >= 1")


@dataclass(frozen=True)
class CEMBoxConfig:
    """Configuration for scale-calibrated, domain-respecting CEM."""

    cem_iters: int = 4
    pop_size: int = 64
    elites: int = 8
    init_std: float = 0.3
    momentum_mean: float = 0.0
    momentum_std: float = 0.7
    std_floor: float = 1e-4
    max_rollouts: Optional[int] = None

    def __post_init__(self) -> None:
        if self.cem_iters < 1 or self.pop_size < 1 or self.elites < 1:
            raise ValueError("cem_iters, pop_size, and elites must be >= 1")


@dataclass
class GNResult:
    """Output and telemetry of one gn_fd_optimize call."""

    best_X: torch.Tensor        # [R, 3] CPU float32
    best_F: torch.Tensor        # [1, V, D] device float32
    best_J: float
    best_S: torch.Tensor        # [V] CPU float32
    J_warm: float
    gn_iters: int
    accepted: int
    rollouts_used: int
    stop_reason: str
    trace: List[Tuple[int, float, float]] = field(default_factory=list)
    alpha_hist: List[float] = field(default_factory=list)
    seq_calls: int = 0
    raw_step_norms: List[float] = field(default_factory=list)
    exec_step_norms: List[float] = field(default_factory=list)
    eff_extrap_ratio: float = 0.0
    alpha_ge4_frac: float = 0.0


@dataclass
class ProposalResult:
    """Output of coarse_proposal; retains features only for the top elites to bound GPU memory."""

    elite_X: torch.Tensor       # [E, R, 3] CPU float32, sorted ascending by J
    elite_F: torch.Tensor       # [E, V, D] device float32
    elite_J: torch.Tensor       # [E] CPU float32
    elite_S: torch.Tensor       # [E, V] CPU float32
    J_warm: float
    rollouts_used: int
    trace: List[Tuple[int, float, float]] = field(default_factory=list)


@dataclass
class CEMBoxResult:
    """Output of cem_box_optimize."""

    iter_rewards: List[torch.Tensor]  # each [V] CPU float32 (elite mean per-view sim)
    iter_means: List[torch.Tensor]    # each [R, 3] CPU float32 (in-domain elite mean)
    iter_stds: List[torch.Tensor]     # each [R, 3] CPU float32
    J_warm: float
    J_elite: float
    J_best: float
    rollouts_used: int
    trace: List[Tuple[int, float, float]] = field(default_factory=list)


# ── Mathematical primitives ────────────────────────────────────────────────────────────────────────────


def build_fd_stencil(
    u: torch.Tensor,
    domain: ActionDomain,
    fd_step: float,
    fd_mode: str = "central",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build batched finite-difference stencil points strictly inside `domain`.

    For each variable i = 3*h + a (step h in 0..R-1, axis a in 0..2):
    - Box [-b, b]^3:
        * central: c = clamp(u_{h,a}, -b + s, b - s), points at c - s and c + s, width 2s
          (s = min(fd_step, b)). Retains full 2s width even at faces via inward shift.
        * forward: u_{h,a} + s if inside [-b, b], else u_{h,a} - s (signed denominator).
    - Per-step L2 ball ||u_h||_2 <= r:
        * central: given orthogonal norm rho_perp = sqrt(||u_h||^2 - u_{h,a}^2),
          chord half-length is b_bar = sqrt(max(r^2 - rho_perp^2, 0)). If b_bar >= s (s = min(fd_step, 0.5*r)),
          shift center c = clamp(u_{h,a}, -b_bar + s, b_bar - s) with u_perp unchanged.
          Near the sphere equator where b_bar < s, pull u_perp radially inward to sqrt(r^2 - s^2)
          and evaluate at +-s along axis a, giving an exact axis-aligned 2s chord inside the ball.
        * forward: evaluate u_h + s e_a if inside ball, else u_h - s e_a if inside ball,
          else step to the farther chord endpoint (or inward-projected axis perturbation on the equator).

    Returns:
        X_stencil: [2*n, R, 3] (central) or [n, R, 3] (forward) CPU float32, strictly inside domain.
        denoms:    [n] CPU float32 (2s > 0 for central; signed delta != 0 for forward).
    """
    u_cpu = domain.project_torch(u.detach().float().cpu())
    R = u_cpu.shape[0]
    n = 3 * R
    r = domain.radius

    if fd_mode == "central":
        pts = u_cpu.unsqueeze(0).repeat(2 * n, 1, 1)
        denoms = torch.empty(n, dtype=torch.float32)
        if domain.is_box:
            s = min(float(fd_step), r)
            for h in range(R):
                for a in range(3):
                    idx = 3 * h + a
                    val = float(u_cpu[h, a])
                    c = min(max(val, -r + s), r - s)
                    lo, hi = max(c - s, -r), min(c + s, r)
                    pts[2 * idx, h, a] = lo
                    pts[2 * idx + 1, h, a] = hi
                    denoms[idx] = hi - lo
        else:
            s = min(float(fd_step), 0.5 * r)
            max_perp = math.sqrt(max(r * r - s * s, 0.0))
            for h in range(R):
                v = u_cpu[h]
                for a in range(3):
                    idx = 3 * h + a
                    va = float(v[a])
                    perp = v.clone()
                    perp[a] = 0.0
                    perp_norm = float(perp.norm())
                    if perp_norm <= max_perp:
                        b_bar = math.sqrt(max(r * r - perp_norm * perp_norm, 0.0))
                        c = min(max(va, -b_bar + s), b_bar - s)
                        lo, hi = c - s, c + s
                        pts[2 * idx, h, a] = lo
                        pts[2 * idx + 1, h, a] = hi
                        denoms[idx] = hi - lo
                    else:
                        # Equator band: shrink orthogonal components slightly to fit full 2s axis chord
                        scale = (max_perp * (1.0 - 1e-6)) / max(perp_norm, 1e-30)
                        base_perp = perp * scale
                        pts[2 * idx, h] = base_perp
                        pts[2 * idx + 1, h] = base_perp
                        pts[2 * idx, h, a] = -s
                        pts[2 * idx + 1, h, a] = s
                        denoms[idx] = 2.0 * s
        pts = domain.project_torch(pts)
        return pts, denoms

    if fd_mode == "forward":
        pts = u_cpu.unsqueeze(0).repeat(n, 1, 1)
        denoms = torch.empty(n, dtype=torch.float32)
        if domain.is_box:
            s = min(float(fd_step), 2.0 * r)
            for h in range(R):
                for a in range(3):
                    idx = 3 * h + a
                    val = float(u_cpu[h, a])
                    if val + s <= r + 1e-9:
                        target = min(val + s, r)
                    else:
                        target = max(val - s, -r)
                    pts[idx, h, a] = target
                    denoms[idx] = target - val
        else:
            s = min(float(fd_step), r)
            for h in range(R):
                v = u_cpu[h]
                for a in range(3):
                    idx = 3 * h + a
                    va = float(v[a])
                    perp_sq = float((v * v).sum()) - va * va
                    b_bar = math.sqrt(max(r * r - max(perp_sq, 0.0), 0.0))
                    if va + s <= b_bar + 1e-9:
                        target = min(va + s, b_bar)
                        pts[idx, h, a] = target
                        denoms[idx] = target - va
                    elif va - s >= -b_bar - 1e-9:
                        target = max(va - s, -b_bar)
                        pts[idx, h, a] = target
                        denoms[idx] = target - va
                    elif b_bar >= 0.5 * s:
                        target = -b_bar if va >= 0.0 else b_bar
                        pts[idx, h, a] = target
                        denoms[idx] = target - va
                    else:
                        cand = v.clone()
                        cand[a] = va + (-s if va > 0.0 else s)
                        cand = domain.project_torch(cand)
                        pts[idx, h] = cand
                        denoms[idx] = float(cand[a]) - va
        pts = domain.project_torch(pts)
        return pts, denoms

    raise ValueError(f"Unknown fd_mode: {fd_mode!r}")


def _resolve_patch_weights(
    patch_w: Optional[torch.Tensor],
    V: int,
    D: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Normalize optional patch weights (`core.Scorer.pw` [1, V, D], [V, D], or [V, P]) to [V, D] fp32 on `device`."""
    if patch_w is None:
        return None
    pw = patch_w.detach().float().to(device)
    if pw.ndim == 3:
        if pw.shape[0] != 1 or pw.shape[1] != V:
            raise ValueError(f"Expected patch_w of shape [1, {V}, D|P], got {tuple(pw.shape)}")
        pw = pw[0]
    elif pw.ndim != 2 or pw.shape[0] != V:
        raise ValueError(f"Expected patch_w of shape [{V}, D|P] or [1, {V}, D|P], got {tuple(pw.shape)}")
    if pw.shape[1] != D:
        if pw.shape[1] <= 0 or D % pw.shape[1] != 0:
            raise ValueError(f"patch_w trailing dim {pw.shape[1]} does not divide feature dim D={D}")
        pw = pw.repeat_interleave(D // pw.shape[1], dim=1)
    if not bool(torch.isfinite(pw).all().item()):
        raise ValueError("patch_w contains non-finite entries")
    if bool((pw < 0.0).any().item()):
        raise ValueError("patch_w must be non-negative")
    return pw


def accumulate_normal_equations(
    F_base: torch.Tensor,
    F_stencil: torch.Tensor,
    denoms: torch.Tensor,
    goal: torch.Tensor,
    view_weights: torch.Tensor,
    loss: str = "l1",
    fd_mode: str = "central",
    delta_frac: float = 0.1,
    delta_floor: float = 1e-8,
    patch_w: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble Gauss-Newton normal equations (H_GN, g) in CPU float64 without VRAM blowup.

    Given residual r_{v,k} = F_{base,v,k} - G_{v,k} (shape [V, D]), optional non-negative patch
    weights p_{v,k} (`core.Scorer.pw`, mean 1 per view when PLAN_PATCH_POW > 0), and Jacobian
    J_{v,k,i} = dF_{v,k}/du_i:
      - loss == "l1" (IRLS majorizer of patch-weighted smoothed L1):
            delta = max(delta_frac * median(|r|), delta_floor)
            W_{v,k} = (w_v / D) * p_{v,k} / sqrt(r_{v,k}^2 + delta^2)
      - loss == "l2" (direct Gauss-Newton on 0.5 * patch-weighted J2):
            W_{v,k} = (w_v / D) * p_{v,k}
    Accumulates view-by-view on device:
        H_GN = sum_v J_v^T W_v J_v   in R^{n x n}
        g    = sum_v J_v^T W_v r_v   in R^{n}
    and transfers only the tiny (n x n) matrix and (n,) vector to CPU float64.
    """
    device = F_base.device
    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, enabled=False)
        if device.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        r_all = (F_base[0].float() - goal[0].float())  # [V, D]
        V, D = r_all.shape
        n = int(denoms.shape[0])
        inv_denoms = (1.0 / denoms.to(device=device, dtype=torch.float32)).unsqueeze(-1)  # [n, 1]
        pw_2d = _resolve_patch_weights(patch_w, V, D, device)

        if loss == "l1":
            if pw_2d is not None:
                active = pw_2d > 0.0
                med = float(r_all[active].abs().median().item()) if bool(active.any().item()) else 0.0
            else:
                med = float(r_all.abs().median().item())
            delta = max(delta_frac * med, delta_floor)
            delta_sq = delta * delta
        elif loss == "l2":
            delta_sq = 0.0
        else:
            raise ValueError(f"Unknown loss: {loss!r}")

        H_cpu = np.zeros((n, n), dtype=np.float64)
        g_cpu = np.zeros(n, dtype=np.float64)
        w_cpu = view_weights.detach().float().cpu().tolist()

        for v in range(V):
            scale_v = float(w_cpu[v]) / float(D)
            if scale_v == 0.0:
                continue
            r_v = r_all[v]  # [D] float32
            if fd_mode == "central":
                F_lo = F_stencil[0::2, v].float()  # [n, D]
                F_hi = F_stencil[1::2, v].float()  # [n, D]
                J_v = (F_hi - F_lo) * inv_denoms  # [n, D]
            else:
                J_v = (F_stencil[:, v].float() - F_base[0, v].float().unsqueeze(0)) * inv_denoms  # [n, D]

            # Rescale by 1/sqrt(D) before matmul to prevent even extreme float32 overflow on large D
            inv_sqrt_D = 1.0 / math.sqrt(float(D))
            sqrt_pw_v = pw_2d[v].sqrt() if pw_2d is not None else None
            if loss == "l1":
                sw_v = torch.rsqrt(r_v * r_v + delta_sq).sqrt()  # [D]
                if sqrt_pw_v is not None:
                    sw_v = sw_v * sqrt_pw_v
                J_v = (J_v * sw_v.unsqueeze(0)) * inv_sqrt_D
                r_weighted = (r_v * sw_v) * inv_sqrt_D
                H_v = (J_v @ J_v.T).to(device="cpu", dtype=torch.float64).numpy()
                g_v = (J_v @ r_weighted).to(device="cpu", dtype=torch.float64).numpy()
                del sw_v, r_weighted
            else:
                if sqrt_pw_v is not None:
                    J_v = (J_v * sqrt_pw_v.unsqueeze(0)) * inv_sqrt_D
                    r_scaled = (r_v * sqrt_pw_v) * inv_sqrt_D
                else:
                    J_v = J_v * inv_sqrt_D
                    r_scaled = r_v * inv_sqrt_D
                H_v = (J_v @ J_v.T).to(device="cpu", dtype=torch.float64).numpy()
                g_v = (J_v @ r_scaled).to(device="cpu", dtype=torch.float64).numpy()
                del r_scaled

            w_v = float(w_cpu[v])
            H_cpu += w_v * H_v
            g_cpu += w_v * g_v
            del J_v, sqrt_pw_v

    H_cpu = 0.5 * (H_cpu + H_cpu.T)
    return H_cpu, g_cpu


def solve_constrained_lm(
    H: np.ndarray,
    g: np.ndarray,
    u: np.ndarray,
    lam: float,
    domain: ActionDomain,
    eigvals: Optional[np.ndarray] = None,
    eigvecs: Optional[np.ndarray] = None,
    max_iters: int = 80,
    tol: float = 1e-10,
) -> np.ndarray:
    """Solve the constrained Levenberg-Marquardt quadratic subproblem in CPU float64:

        d* = argmin_{d in R^n}  0.5 * d^T (H + lam I) d + g^T d   subject to  u + d in C

    Uses an exact unconstrained fast path (via the eigendecomposition of H) and, when active
    constraints bind, Nesterov-accelerated projected gradient with O'Donoghue-Candes adaptive
    restart using exact strong-convexity / smoothness constants mu = lam_min(H) + lam and
    L = lam_max(H) + lam. Scales as O(n^2) per iteration with zero active-set enumeration.
    """
    n = g.shape[0]
    u_flat = np.asarray(u, dtype=np.float64).reshape(n)
    g_flat = np.asarray(g, dtype=np.float64).reshape(n)
    lam_val = max(float(lam), 1e-15)

    if eigvals is None or eigvecs is None:
        H_sym = 0.5 * (H + H.T)
        eigvals, eigvecs = np.linalg.eigh(H_sym)
        eigvals = np.maximum(eigvals, 0.0)

    M_eigs = eigvals + lam_val
    d_unc = -(eigvecs @ ((eigvecs.T @ g_flat) / M_eigs))
    if domain.contains_numpy(u_flat + d_unc, tol=1e-12):
        return domain.project_numpy(u_flat + d_unc) - u_flat

    M = H + lam_val * np.eye(n, dtype=np.float64)

    def quad_val(vec: np.ndarray) -> float:
        return float(0.5 * np.dot(vec, M @ vec) + np.dot(g_flat, vec))

    # Warm-start from projected unconstrained step when it lowers the quadratic model
    d_proj = domain.project_numpy(u_flat + d_unc) - u_flat
    q_proj = quad_val(d_proj)
    if q_proj < 0.0:
        d = d_proj.copy()
        best_d, best_q = d_proj, q_proj
    else:
        d = np.zeros(n, dtype=np.float64)
        best_d, best_q = d.copy(), 0.0

    L = float(M_eigs[-1])
    mu = float(M_eigs[0])
    inv_L = 1.0 / L
    sqrt_L, sqrt_mu = math.sqrt(L), math.sqrt(mu)
    beta = (sqrt_L - sqrt_mu) / (sqrt_L + sqrt_mu)
    tol_sq = tol * tol

    y = d.copy()
    for _ in range(max_iters):
        grad_y = M @ y + g_flat
        d_next = domain.project_numpy(u_flat + y - inv_L * grad_y) - u_flat
        step = d_next - d
        diff_y = y - d_next
        if float(np.dot(step, step)) <= tol_sq and float(np.dot(diff_y, diff_y)) <= tol_sq:
            d = d_next
            break
        # Adaptive gradient restart prevents Nesterov oscillations near active boundaries
        if float(np.dot(diff_y, step)) > 0.0:
            y = d_next.copy()
        else:
            y = d_next + beta * step
        d = d_next

    q_final = quad_val(d)
    if q_final <= best_q:
        return d
    return best_d


def select_diverse_elites(
    X: torch.Tensor,
    J: torch.Tensor,
    top_m: int,
    pool_k: int = 8,
    min_dist: float = 1e-3,
) -> List[int]:
    """Pick up to `top_m` indices from `X` [N, R, 3]: always #1 lowest-J, then farthest-point
    Euclidean selection among the top `pool_k` elites so multimodal routes (e.g. obstacle detours)
    are both represented.
    """
    N = len(X)
    if N == 0:
        return []
    order = torch.argsort(J).tolist()
    elites = order[: min(pool_k, N)]
    selected = [elites[0]]
    if top_m <= 1 or len(elites) <= 1:
        return selected

    flat = X.reshape(N, -1).float()
    remaining = list(elites[1:])
    while len(selected) < top_m and remaining:
        sel_vecs = flat[selected]  # [S, 3R]
        rem_vecs = flat[remaining]  # [M, 3R]
        dists = torch.cdist(rem_vecs, sel_vecs).min(dim=1).values  # [M]
        best_pos = int(dists.argmax().item())
        if float(dists[best_pos].item()) < min_dist:
            break
        selected.append(remaining.pop(best_pos))
    return selected


# ── Shaped latent + optimal-control objective (Wave 2: norm, change_norm, smoothness, straightening) ────


def build_action_reg_matrix(R: int, reg_u: float = 0.0, reg_smooth: float = 0.0) -> np.ndarray:
    """Exact PSD quadratic Hessian R_mat [3R, 3R] in float64 for:

        0.5 * reg_u * sum_h ||u_h||_2^2 + 0.5 * reg_smooth * sum_{h=1}^{R-1} ||u_h - u_{h-1}||_2^2
    """
    n = 3 * R
    M = np.zeros((n, n), dtype=np.float64)
    if reg_u > 0.0:
        M += float(reg_u) * np.eye(n, dtype=np.float64)
    if reg_smooth > 0.0 and R >= 2:
        w = float(reg_smooth)
        for h in range(R - 1):
            for a in range(3):
                i = 3 * h + a
                j = 3 * (h + 1) + a
                M[i, i] += w
                M[j, j] += w
                M[i, j] -= w
                M[j, i] -= w
    return M


class ShapedObjective:
    """Composable test-time planning objective shared identically across gn_fd, cem_gn, cem_box, and h_gn.

    cost_mode:
      - "native":      unchanged RoboJEPA view-weighted L1 distance |F - G|
      - "norm":        per-token L2-normalized cosine least squares 0.5 * mean((F_hat - G_hat)^2) = 1 - cos
                       (contraction-immune and C^inf smooth for Gauss-Newton)
      - "change_norm": per-token normalized residual weighted by initial scene-to-goal change ||z0_p - G_p||^2
                       (silences static background patches and amplifies arm/goal/object signal)

    Optional regularizers:
      - reg_u:      0.5 * reg_u * sum_h ||u_h||_2^2 (enters H_GN analytically)
      - reg_smooth: 0.5 * reg_smooth * sum_h ||u_h - u_{h-1}||_2^2 (enters H_GN analytically)
      - reg_curv:   Temporal Straightening (arXiv:2603.12231v3) test-time latent curvature penalty on
                    consecutive predicted displacements dz_h = z_{h+1} - z_h (zero extra rollouts)
    """

    def __init__(
        self,
        goal_raw: torch.Tensor,
        view_weights: torch.Tensor,
        embed_dim: int = 1,
        z0_raw: Optional[torch.Tensor] = None,
        cost_mode: str = "native",
        reg_u: float = 0.0,
        reg_smooth: float = 0.0,
        reg_curv: float = 0.0,
        change_floor: float = 0.15,
        pw: Optional[torch.Tensor] = None,
    ) -> None:
        if cost_mode not in ("native", "norm", "change_norm"):
            raise ValueError(f"Unknown PLAN_COST_MODE={cost_mode!r} (expected native|norm|change_norm)")
        self.cost_mode = cost_mode
        self.reg_u = max(0.0, float(reg_u))
        self.reg_smooth = max(0.0, float(reg_smooth))
        self.reg_curv = max(0.0, float(reg_curv))
        self.device = goal_raw.device
        self.goal_raw = goal_raw.detach().float().to(self.device)
        self.view_weights = view_weights.detach().float().to(self.device)
        self.z0_raw = z0_raw.detach().float().to(self.device) if z0_raw is not None else None
        V = int(self.goal_raw.shape[1])
        D = int(self.goal_raw.shape[-1])
        self.tok_dim = embed_dim if (embed_dim > 1 and D % embed_dim == 0) else D
        self.n_tokens = D // self.tok_dim
        self.sqrt_c = math.sqrt(float(self.tok_dim))
        self.is_cosine = cost_mode in ("norm", "change_norm")
        pw_2d = _resolve_patch_weights(pw, V, D, self.device)
        self.pw: Optional[torch.Tensor] = pw_2d.unsqueeze(0) if pw_2d is not None else None

        autocast_ctx = (
            torch.amp.autocast(device_type=self.device.type, enabled=False)
            if self.device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            self.patch_sqrt_alpha: Optional[torch.Tensor] = None
            if cost_mode == "change_norm" and self.z0_raw is not None and self.n_tokens > 1:
                z0_hat = self._norm_tokens_4d(self.z0_raw)
                g_hat = self._norm_tokens_4d(self.goal_raw)
                delta = (z0_hat - g_hat).norm(dim=-1) / self.sqrt_c  # [1, V, P]
                raw_w = float(change_floor) + delta.square()
                alpha = raw_w / raw_w.mean(dim=-1, keepdim=True).clamp_min(1e-8)
                self.patch_sqrt_alpha = alpha.sqrt().unsqueeze(-1)  # [1, V, P, 1]
            self.goal_phi = self.phi(self.goal_raw)

    def _norm_tokens_4d(self, F: torch.Tensor) -> torch.Tensor:
        N, V, D = F.shape
        toks = F.float().reshape(N, V, self.n_tokens, self.tok_dim)
        norms = toks.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return toks * (self.sqrt_c / norms)

    def phi(self, F: torch.Tensor) -> torch.Tensor:
        """Transform features [N, V, D] into the optimization residual space [N, V, D] in fp32."""
        if self.cost_mode == "native":
            return F.float()
        autocast_ctx = (
            torch.amp.autocast(device_type=F.device.type, enabled=False)
            if F.device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            N, V, D = F.shape
            F_hat = self._norm_tokens_4d(F)
            if self.patch_sqrt_alpha is not None:
                F_hat = F_hat * self.patch_sqrt_alpha.to(F_hat.device)
            return F_hat.reshape(N, V, D)

    def latent_cost(self, F_phi: torch.Tensor) -> torch.Tensor:
        """Scalar latent cost [N] on device in fp32."""
        diff = F_phi.float() - self.goal_phi.to(F_phi.device)
        if self.is_cosine:
            # 0.5 * mean((sqrt(C)*unit(F) - sqrt(C)*unit(G))^2) = mean_p(alpha_p * (1 - cos(f_p, g_p)))
            err = 0.5 * diff.square()
        else:
            err = diff.abs()
        if self.pw is not None:
            err = err * self.pw.to(F_phi.device)
        per_view = err.mean(-1)
        return (per_view * self.view_weights.to(F_phi.device)).sum(-1)

    def per_view_sims(self, F_phi: torch.Tensor) -> torch.Tensor:
        diff = F_phi.float() - self.goal_phi.to(F_phi.device)
        if self.is_cosine:
            err = 0.5 * diff.square()
        else:
            err = diff.abs()
        if self.pw is not None:
            err = err * self.pw.to(F_phi.device)
        return -err.mean(-1)

    def action_penalty_cpu(self, X_cpu: torch.Tensor) -> torch.Tensor:
        """Exact quadratic action effort + smoothness penalty [N] in CPU float32."""
        N = X_cpu.shape[0]
        pen = torch.zeros(N, dtype=torch.float32)
        if self.reg_u > 0.0:
            pen = pen + 0.5 * self.reg_u * X_cpu.float().square().sum(dim=(1, 2))
        if self.reg_smooth > 0.0 and X_cpu.shape[1] >= 2:
            du = X_cpu[:, 1:].float() - X_cpu[:, :-1].float()
            pen = pen + 0.5 * self.reg_smooth * du.square().sum(dim=(1, 2))
        return pen

    def curv_penalty_cpu(self, F_all: torch.Tensor, R: int) -> torch.Tensor:
        """Test-time Temporal Straightening penalty (arXiv:2603.12231v3) on [N, V, R*D] rollouts."""
        N, V, total_D = F_all.shape
        if self.reg_curv <= 0.0 or R < 2:
            return torch.zeros(N, dtype=torch.float32)
        D = total_D // R
        autocast_ctx = (
            torch.amp.autocast(device_type=F_all.device.type, enabled=False)
            if F_all.device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            seq = F_all.float().reshape(N, V, R, D).permute(0, 2, 1, 3)  # [N, R, V, D]
            if self.z0_raw is not None:
                z0 = self.z0_raw.to(seq.device).unsqueeze(1).expand(N, 1, V, D)
                seq = torch.cat([z0, seq], dim=1)  # [N, R+1, V, D]
            if seq.shape[1] < 3:
                return torch.zeros(N, dtype=torch.float32)
            dz = seq[:, 1:] - seq[:, :-1]  # [N, T-1, V, D]
            dz0 = dz[:, :-1]
            dz1 = dz[:, 1:]
            dot = (dz0 * dz1).sum(dim=-1)
            denom = (dz0.norm(dim=-1) * dz1.norm(dim=-1)).clamp_min(1e-6)
            curv_view = (1.0 - (dot / denom).clamp(-1.0, 1.0)).mean(dim=1)  # [N, V]
            pen = self.reg_curv * (curv_view * self.view_weights.to(seq.device)).sum(dim=-1)
            return pen.detach().float().cpu()

    def reg_matrix(self, R: int) -> Optional[np.ndarray]:
        if self.reg_u <= 0.0 and self.reg_smooth <= 0.0:
            return None
        return build_action_reg_matrix(R, self.reg_u, self.reg_smooth)


# ── Core optimization engines ──────────────────────────────────────────────────────────────────────────


def _eval_batch(
    problem,
    X_cpu: torch.Tensor,
    obj: Optional[ShapedObjective] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a batch X_cpu [N, R, 3] with no_grad; returns (F_opt [N, V, D], J_opt [N] CPU float32)."""
    X_dev = X_cpu.to(device=problem.device, dtype=torch.float32)
    R = int(X_cpu.shape[1])
    need_every = obj is not None and obj.reg_curv > 0.0 and R >= 2
    try:
        with torch.no_grad():  # the precision is the call's (core.fp32)
            if obj is None:
                F = problem.features(X_dev)
                J = problem.score.J(F).detach().float().cpu()
                return F, J
            if need_every:
                F_all = problem.features(X_dev, every=True)
                D = F_all.shape[-1] // R
                F_last = F_all[..., (R - 1) * D :]
                F_phi = obj.phi(F_last)
                J_lat = obj.latent_cost(F_phi).detach().float().cpu()
                J_curv = obj.curv_penalty_cpu(F_all, R)
                del F_all
                J = J_lat + obj.action_penalty_cpu(X_cpu) + J_curv
                return F_phi, J
            F_raw = problem.features(X_dev)
            F_phi = obj.phi(F_raw)
            J_lat = obj.latent_cost(F_phi).detach().float().cpu()
            J = J_lat + obj.action_penalty_cpu(X_cpu)
            return F_phi, J
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[ray_gn] CUDA OOM in _eval_batch(batch={tuple(X_cpu.shape)}, need_every={need_every}): {exc}",
            flush=True,
        )
        raise


def gn_fd_optimize(
    problem,
    R: int,
    domain: ActionDomain,
    cfg: GNConfig,
    warm: Optional[torch.Tensor] = None,
    init_state: Optional[Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]] = None,
    rollout_getter: Optional[Callable[[], int]] = None,
    t0: Optional[float] = None,
    obj: Optional[ShapedObjective] = None,
) -> GNResult:
    """Finite-difference damped Gauss-Newton / Levenberg-Marquardt in 3R dimensions.

    - Evaluates warm start (zeros + shifted prev_actions clamped into domain) in 1 batch unless
      `init_state = (u0, F0, J0, S0)` is provided by a hybrid caller (zero redundant rollouts).
    - Linearizes via batched central (2*3R) or forward (3R) finite differences inside `domain`.
    - Tests up to 4 damping values `lam * [0.25, 1.0, 4.0, 16.0]` in ONE batched rollout call.
    - Accepts strictly on native L1 cost J(F), adapts damping, and reuses the cached Jacobian on
      damping retries when a step is rejected.
    """
    t_start = time.time() if t0 is None else t0
    n = 3 * R
    n_stencil = 2 * n if cfg.fd_mode == "central" else n
    rollouts_used = 0
    seq_calls = 0
    trace: List[Tuple[int, float, float]] = []
    R_mat = obj.reg_matrix(R) if obj is not None else None
    goal_opt = obj.goal_phi if obj is not None else problem.score.goal
    w_opt = obj.view_weights if obj is not None else problem.score.w
    pw_opt = obj.pw if obj is not None else getattr(problem.score, "pw", None)
    eff_loss = "l2" if (obj is not None and obj.is_cosine) else cfg.loss

    def _sims_of(F_one: torch.Tensor) -> torch.Tensor:
        if obj is not None:
            return obj.per_view_sims(F_one)[0].detach().float().cpu()
        return problem.score.per_view_sims(F_one)[0].detach().float().cpu()

    def total_rollouts() -> int:
        return rollout_getter() if rollout_getter is not None else rollouts_used

    # 1. Establish starting point (zero + optional warm start, or pre-evaluated elite)
    if init_state is not None:
        u_cur = domain.project_torch(init_state[0].detach().float().cpu())
        F_cur = init_state[1]
        J_cur = float(init_state[2])
        S_cur = init_state[3].detach().float().cpu()
        J_warm = J_cur
    else:
        u_zero = torch.zeros(R, 3, dtype=torch.float32)
        init_batch = [u_zero]
        has_distinct_warm = False
        if warm is not None:
            u_warm = domain.project_torch(warm.detach().float().cpu())
            if float((u_warm - u_zero).norm().item()) > 1e-6:
                init_batch.append(u_warm)
                has_distinct_warm = True
        X_init = torch.stack(init_batch, dim=0)
        F_init, J_init = _eval_batch(problem, X_init, obj=obj)
        rollouts_used += len(X_init)
        seq_calls += 1

        # Pick strictly lower-J start (finite-safe)
        J_clean = torch.where(torch.isfinite(J_init), J_init, torch.full_like(J_init, math.inf))
        best_i = int(J_clean.argmin().item())
        u_cur = X_init[best_i].clone()
        F_cur = F_init[best_i : best_i + 1]
        J_cur = float(J_clean[best_i].item())
        S_cur = _sims_of(F_cur)
        J_warm = float(J_clean[1].item()) if has_distinct_warm else float(J_clean[0].item())
        trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))

    if not math.isfinite(J_cur) or cfg.max_iters == 0:
        return GNResult(
            best_X=u_cur, best_F=F_cur, best_J=J_cur, best_S=S_cur,
            J_warm=J_warm, gn_iters=0, accepted=0, rollouts_used=rollouts_used,
            stop_reason="nonfinite_init" if not math.isfinite(J_cur) else "zero_iters",
            trace=trace, seq_calls=seq_calls,
        )

    gn_iters = 0
    accepted = 0
    alpha_hist: List[float] = []
    raw_step_norms: List[float] = []
    exec_step_norms: List[float] = []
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
    st_best_J = math.inf
    st_best_X: Optional[torch.Tensor] = None
    st_best_F: Optional[torch.Tensor] = None

    while True:
        if need_linearise:
            if gn_iters >= cfg.max_iters:
                stop_reason = "max_iters"
                break
            if rollouts_used + n_stencil + 1 > cfg.max_rollouts:
                stop_reason = "max_rollouts"
                break

            X_stencil, denoms = build_fd_stencil(u_cur, domain, cfg.fd_step, cfg.fd_mode)
            F_stencil, J_stencil = _eval_batch(problem, X_stencil, obj=obj)
            rollouts_used += len(X_stencil)
            seq_calls += 1
            gn_iters += 1

            # Retain best stencil point across retries of this linearisation (already paid for)
            J_st_clean = torch.where(torch.isfinite(J_stencil), J_stencil, torch.full_like(J_stencil, math.inf))
            st_best_idx = int(J_st_clean.argmin().item())
            st_best_J = float(J_st_clean[st_best_idx].item())
            st_best_X = X_stencil[st_best_idx].clone()
            st_best_F = F_stencil[st_best_idx : st_best_idx + 1]

            if not bool(torch.isfinite(F_stencil).all().item()):
                stop_reason = "nonfinite_stencil"
                break

            H_gn, g_gn = accumulate_normal_equations(
                F_cur, F_stencil, denoms, goal_opt, w_opt,
                loss=eff_loss, fd_mode=cfg.fd_mode,
                delta_frac=cfg.delta_frac, delta_floor=cfg.delta_floor,
                patch_w=pw_opt,
            )
            del F_stencil
            if R_mat is not None:
                u_cur_flat = u_cur.numpy().astype(np.float64).reshape(n)
                H_gn = H_gn + R_mat
                g_gn = g_gn + (R_mat @ u_cur_flat)
            if not (np.all(np.isfinite(H_gn)) and np.all(np.isfinite(g_gn))):
                stop_reason = "nonfinite_normal_eq"
                break
            if float(np.linalg.norm(g_gn)) <= 1e-15:
                stop_reason = "zero_grad"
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

        # 2. Generate deduplicated trial candidates:
        #    (a) projected geometric ray search along the primary constrained LM step (handles
        #        curved-manifold orthogonal residuals where ||d_GN|| << distance to goal)
        #    (b) alternative LM trust-region dampings (safety when alpha=1 overshoots)
        remaining = cfg.max_rollouts - rollouts_used
        if remaining < 1:
            stop_reason = "max_rollouts"
            break

        u_flat = u_cur.numpy().astype(np.float64).reshape(n)
        cand_list: List[torch.Tensor] = []
        cand_mults: List[float] = []
        cand_alphas: List[float] = []
        assert H_gn is not None and g_gn is not None and lam is not None

        def _maybe_add(u_np: np.ndarray, mult_val: float, alpha_val: float) -> bool:
            if len(cand_list) >= remaining:
                return False
            step_norm = float(np.linalg.norm(u_np - u_flat))
            if step_norm < cfg.step_tol_m:
                return False
            u_t = torch.from_numpy(u_np.astype(np.float32).reshape(R, 3))
            if any(float((u_t - prev_c).norm().item()) < cfg.step_tol_m for prev_c in cand_list):
                return False
            cand_list.append(u_t)
            cand_mults.append(mult_val)
            cand_alphas.append(alpha_val)
            return True

        lam_base = min(max(lam, lam_min), lam_max)
        d_base = solve_constrained_lm(
            H_gn, g_gn, u_flat, lam_base, domain,
            eigvals=eigvals, eigvecs=eigvecs,
            max_iters=cfg.qp_max_iters, tol=cfg.qp_tol,
        )
        d_base_norm = float(np.linalg.norm(d_base))
        for alpha in cfg.step_alphas:
            u_try_np = domain.project_numpy(u_flat + float(alpha) * d_base)
            _maybe_add(u_try_np, 1.0, float(alpha))

        for mult in cfg.damping_multipliers:
            if abs(float(mult) - 1.0) < 1e-12:
                continue
            lam_try = min(max(lam * mult, lam_min), lam_max)
            d_try = solve_constrained_lm(
                H_gn, g_gn, u_flat, lam_try, domain,
                eigvals=eigvals, eigvecs=eigvecs,
                max_iters=cfg.qp_max_iters, tol=cfg.qp_tol,
            )
            u_try_np = domain.project_numpy(u_flat + d_try)
            _maybe_add(u_try_np, float(mult), 1.0)

        if not cand_list:
            # If the stencil itself found a strictly better point, keep it before stopping
            if st_best_J < J_cur and st_best_X is not None and st_best_F is not None:
                u_prev = u_cur
                u_cur = st_best_X
                F_cur = st_best_F
                J_cur = st_best_J
                S_cur = _sims_of(F_cur)
                accepted += 1
                alpha_hist.append(0.0)
                raw_step_norms.append(d_base_norm)
                exec_step_norms.append(float((u_cur - u_prev).double().norm().item()))
                trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
            stop_reason = "step_tol"
            break

        # 3. ONE batched rollout across all trial candidates; select strictly by J
        X_cand = torch.stack(cand_list, dim=0)
        F_cand, J_cand = _eval_batch(problem, X_cand, obj=obj)
        rollouts_used += len(X_cand)
        seq_calls += 1

        J_c_clean = torch.where(torch.isfinite(J_cand), J_cand, torch.full_like(J_cand, math.inf))
        best_c = int(J_c_clean.argmin().item())
        best_c_J = float(J_c_clean[best_c].item())

        if best_c_J < J_cur:
            u_prev = u_cur
            u_cur = X_cand[best_c].clone()
            F_cur = F_cand[best_c : best_c + 1]
            J_cur = best_c_J
            S_cur = _sims_of(F_cur)
            accepted += 1
            m_best = cand_mults[best_c]
            a_best = cand_alphas[best_c]
            alpha_hist.append(a_best)
            raw_step_norms.append(d_base_norm)
            exec_step_norms.append(float((u_cur - u_prev).double().norm().item()))
            if a_best > 1.0:
                lam = min(max(lam * 0.5, lam_min), lam_max)
            elif a_best < 1.0:
                lam = min(max(lam * 2.0, lam_min), lam_max)
            else:
                lam = min(max(lam * m_best, lam_min), lam_max)
            need_linearise = True
            trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
        else:
            # Rejected all trials at this linearisation: grow damping and retry same Jacobian
            trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
            reject_retries += 1
            if reject_retries > cfg.max_reject_retries or lam >= lam_max * 0.5:
                # If a stencil evaluation beat J_cur, keep it as final best
                if st_best_J < J_cur and st_best_X is not None and st_best_F is not None:
                    u_prev = u_cur
                    u_cur = st_best_X
                    F_cur = st_best_F
                    J_cur = st_best_J
                    S_cur = _sims_of(F_cur)
                    accepted += 1
                    alpha_hist.append(0.0)
                    raw_step_norms.append(d_base_norm)
                    exec_step_norms.append(float((u_cur - u_prev).double().norm().item()))
                    trace.append((total_rollouts(), J_cur, round(time.time() - t_start, 3)))
                stop_reason = "rejected"
                break
            lam = min(lam * 64.0, lam_max)

    gn_ratios = [
        e / max(r, 1e-9)
        for a, r, e in zip(alpha_hist, raw_step_norms, exec_step_norms)
        if a > 0.0
    ]
    eff_extrap_ratio = float(sum(gn_ratios) / len(gn_ratios)) if gn_ratios else 0.0
    alpha_ge4_frac = (
        float(sum(1 for a in alpha_hist if a >= 4.0) / len(alpha_hist))
        if alpha_hist
        else 0.0
    )

    return GNResult(
        best_X=u_cur,
        best_F=F_cur,
        best_J=J_cur,
        best_S=S_cur,
        J_warm=J_warm,
        gn_iters=gn_iters,
        accepted=accepted,
        rollouts_used=rollouts_used,
        stop_reason=stop_reason,
        trace=trace,
        alpha_hist=alpha_hist,
        seq_calls=seq_calls,
        raw_step_norms=raw_step_norms,
        exec_step_norms=exec_step_norms,
        eff_extrap_ratio=eff_extrap_ratio,
        alpha_ge4_frac=alpha_ge4_frac,
    )


def _sample_initial_proposal(
    n_samples: int,
    R: int,
    domain: ActionDomain,
    init_std: float,
    warm: Optional[torch.Tensor],
) -> torch.Tensor:
    """Draw `n_samples` trajectories in `domain` with broad global coverage (+ local warm coverage)."""
    has_warm = warm is not None and float(warm.norm().item()) > 1e-6
    if domain.is_box:
        r = domain.radius
        if has_warm and n_samples >= 2:
            n_unif = n_samples // 2
            n_local = n_samples - n_unif
            X_unif = torch.empty(n_unif, R, 3, dtype=torch.float32).uniform_(-r, r)
            local_std = min(float(init_std), 0.7 * r)
            X_local = domain.project_torch(warm.unsqueeze(0) + local_std * torch.randn(n_local, R, 3))
            return torch.cat([X_unif, X_local], dim=0)
        return torch.empty(n_samples, R, 3, dtype=torch.float32).uniform_(-r, r)

    # L2 ball domain: global Gaussian draws around 0 (+ local around warm if present)
    std = float(init_std)
    if has_warm and n_samples >= 2:
        n_glob = n_samples // 2
        n_local = n_samples - n_glob
        X_glob = domain.project_torch(std * torch.randn(n_glob, R, 3))
        X_local = domain.project_torch(warm.unsqueeze(0) + std * torch.randn(n_local, R, 3))
        return torch.cat([X_glob, X_local], dim=0)
    return domain.project_torch(std * torch.randn(n_samples, R, 3))


def coarse_proposal(
    problem,
    R: int,
    domain: ActionDomain,
    cfg: ProposalConfig,
    warm: Optional[torch.Tensor] = None,
    keep_top_k: int = 8,
    max_rollouts: Optional[int] = None,
    rollout_getter: Optional[Callable[[], int]] = None,
    t0: Optional[float] = None,
    obj: Optional[ShapedObjective] = None,
) -> ProposalResult:
    """Coarse global proposal in `domain` (+ zero and warm-start anchors), with optional mini-CEM.

    Evaluates round 0 (`proposal_n` random trajectories + zero + warm start) in ONE batched rollout
    call. Only retains features `F` for the top `keep_top_k` elites across rounds to keep GPU
    memory small.
    """
    t_start = time.time() if t0 is None else t0
    rollouts_used = 0
    trace: List[Tuple[int, float, float]] = []

    def total_rollouts() -> int:
        return rollout_getter() if rollout_getter is not None else rollouts_used

    u_zero = torch.zeros(R, 3, dtype=torch.float32)
    u_warm = domain.project_torch(warm.detach().float().cpu()) if warm is not None else None
    has_distinct_warm = u_warm is not None and float((u_warm - u_zero).norm().item()) > 1e-6

    anchors = [u_zero] + ([u_warm] if has_distinct_warm else [])
    n_rand = cfg.proposal_n
    if max_rollouts is not None:
        n_rand = max(0, min(n_rand, max_rollouts - len(anchors)))

    if n_rand > 0:
        X_rand = _sample_initial_proposal(n_rand, R, domain, cfg.init_std, u_warm if has_distinct_warm else None)
        X_round0 = torch.cat([torch.stack(anchors, dim=0), X_rand], dim=0)
    else:
        X_round0 = torch.stack(anchors, dim=0)

    F_r0, J_r0 = _eval_batch(problem, X_round0, obj=obj)
    rollouts_used += len(X_round0)
    J_r0_clean = torch.where(torch.isfinite(J_r0), J_r0, torch.full_like(J_r0, math.inf))
    J_warm = float(J_r0_clean[1].item()) if has_distinct_warm else float(J_r0_clean[0].item())

    k_store = max(keep_top_k, cfg.proposal_elites, cfg.top_m)

    def prune_top(X_all: torch.Tensor, F_all: torch.Tensor, J_all: torch.Tensor):
        k_eff = min(k_store, len(J_all))
        idx = torch.argsort(J_all)[:k_eff]
        return X_all[idx], F_all[idx.to(F_all.device)], J_all[idx]

    elite_X, elite_F, elite_J = prune_top(X_round0, F_r0, J_r0_clean)
    del F_r0
    trace.append((total_rollouts(), float(elite_J[0].item()), round(time.time() - t_start, 3)))

    # Optional mini-CEM refinement rounds (keep cumulative top-k elites so bimodal basins are never lost)
    for _ in range(1, cfg.proposal_iters):
        n_next = cfg.proposal_n
        if max_rollouts is not None:
            n_next = min(n_next, max_rollouts - rollouts_used)
        if n_next <= 0:
            break
        k_fit = min(cfg.proposal_elites, len(elite_X))
        fit_X = elite_X[:k_fit]
        mu = fit_X.mean(dim=0)
        sigma = fit_X.std(dim=0, unbiased=False).clamp_min(1e-3) if k_fit > 1 else torch.full_like(mu, 0.25 * domain.radius)
        X_new = domain.project_torch(mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(n_next, R, 3))
        F_new, J_new = _eval_batch(problem, X_new, obj=obj)
        rollouts_used += len(X_new)
        J_new_clean = torch.where(torch.isfinite(J_new), J_new, torch.full_like(J_new, math.inf))

        X_cat = torch.cat([elite_X, X_new], dim=0)
        F_cat = torch.cat([elite_F, F_new], dim=0)
        J_cat = torch.cat([elite_J, J_new_clean], dim=0)
        elite_X, elite_F, elite_J = prune_top(X_cat, F_cat, J_cat)
        del F_new, F_cat
        trace.append((total_rollouts(), float(elite_J[0].item()), round(time.time() - t_start, 3)))

    elite_S = (obj.per_view_sims(elite_F) if obj is not None else problem.score.per_view_sims(elite_F)).detach().float().cpu()
    return ProposalResult(
        elite_X=elite_X,
        elite_F=elite_F,
        elite_J=elite_J,
        elite_S=elite_S,
        J_warm=J_warm,
        rollouts_used=rollouts_used,
        trace=trace,
    )


def cem_box_optimize(
    problem,
    R: int,
    domain: ActionDomain,
    cfg: CEMBoxConfig,
    warm: Optional[torch.Tensor] = None,
    rollout_getter: Optional[Callable[[], int]] = None,
    t0: Optional[float] = None,
    obj: Optional[ShapedObjective] = None,
) -> CEMBoxResult:
    """Scale-calibrated CEM respecting per-step box or L2-ball constraints on every iteration."""
    t_start = time.time() if t0 is None else t0
    rollouts_used = 0
    trace: List[Tuple[int, float, float]] = []

    def total_rollouts() -> int:
        return rollout_getter() if rollout_getter is not None else rollouts_used

    mu = domain.project_torch(warm.detach().float().cpu()) if warm is not None else torch.zeros(R, 3, dtype=torch.float32)
    sigma = torch.full((R, 3), float(cfg.init_std), dtype=torch.float32)

    iter_rewards: List[torch.Tensor] = []
    iter_means: List[torch.Tensor] = []
    iter_stds: List[torch.Tensor] = []
    best_J = math.inf
    J_warm = math.inf
    J_elite = math.inf

    for it in range(cfg.cem_iters):
        pop = cfg.pop_size
        if cfg.max_rollouts is not None:
            pop = min(pop, cfg.max_rollouts - rollouts_used)
        if pop <= 0:
            break

        X_pop = domain.project_torch(mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(pop, R, 3))
        if it == 0:
            # Include exact warm-start mean as candidate 0 so J_warm is measured without extra rollouts
            X_pop[0] = mu

        F_pop, J_pop = _eval_batch(problem, X_pop, obj=obj)
        rollouts_used += len(X_pop)
        J_clean = torch.where(torch.isfinite(J_pop), J_pop, torch.full_like(J_pop, math.inf))
        if it == 0:
            J_warm = float(J_clean[0].item())

        k_elites = max(1, min(cfg.elites, pop))
        elite_idx = torch.argsort(J_clean)[:k_elites]
        elites_X = X_pop[elite_idx]
        elites_J = J_clean[elite_idx]
        elites_F = F_pop[elite_idx.to(F_pop.device)]
        elites_S = (obj.per_view_sims(elites_F) if obj is not None else problem.score.per_view_sims(elites_F)).detach().float().cpu()

        best_J = min(best_J, float(elites_J[0].item()))
        J_elite = float(elites_J.mean().item())

        new_mu = elites_X.mean(dim=0)
        new_sigma = elites_X.std(dim=0, unbiased=False) if k_elites > 1 else torch.full_like(sigma, cfg.std_floor)
        mu = domain.project_torch(cfg.momentum_mean * mu + (1.0 - cfg.momentum_mean) * new_mu)
        sigma = (cfg.momentum_std * sigma + (1.0 - cfg.momentum_std) * new_sigma).clamp_min(cfg.std_floor)

        iter_rewards.append(elites_S.mean(dim=0))
        iter_means.append(mu.clone())
        iter_stds.append(sigma.clone())
        trace.append((total_rollouts(), J_elite, round(time.time() - t_start, 3)))
        del F_pop, elites_F

    if not iter_means:
        iter_means = [mu.clone()]
        iter_stds = [sigma.clone()]
        iter_rewards = [torch.zeros(problem.score.goal.shape[1], dtype=torch.float32)]

    return CEMBoxResult(
        iter_rewards=iter_rewards,
        iter_means=iter_means,
        iter_stds=iter_stds,
        J_warm=J_warm,
        J_elite=J_elite,
        J_best=best_J,
        rollouts_used=rollouts_used,
        trace=trace,
    )


# ── The planners ───────────────────────────────────────────────────────────────────────────────────────


def _gn_config(default_iters: int) -> GNConfig:
    alphas_env = os.environ.get("PLAN_GN_ALPHAS", "").strip()
    if alphas_env:
        step_alphas = tuple(float(tok) for tok in alphas_env.split(",") if tok.strip())
    else:
        step_alphas = (0.25, 1.0, 2.0, 4.0, 8.0, 16.0)
    return GNConfig(
        loss=os.environ.get("PLAN_LOSS", "l1"),
        fd_mode=os.environ.get("PLAN_FD_MODE", "central"),
        fd_step=core.env("PLAN_FD_STEP", 0.02),
        max_iters=core.env("PLAN_GN_ITERS", default_iters),
        max_rollouts=core.env("PLAN_MAX_ROLLOUTS", 250),
        lambda_init_rel=core.env("PLAN_GN_LAMBDA_REL", 1e-3),
        step_alphas=step_alphas,
        step_tol_m=core.env("PLAN_STEP_TOL", 5e-4),
    )


def _proposal_config(domain: ActionDomain, kw: dict, default_top_m: int = 1) -> ProposalConfig:
    raw_std = float(kw.get("robot_init_std", 0.3))
    default_std = min(raw_std, 0.7 * domain.radius)
    return ProposalConfig(
        proposal_n=core.env("PLAN_PROPOSAL_N", 64),
        proposal_iters=core.env("PLAN_PROPOSAL_ITERS", 1),
        proposal_elites=core.env("PLAN_PROPOSAL_ELITES", 8),
        top_m=core.env("PLAN_TOP_M", default_top_m),
        init_std=core.env("PLAN_INIT_STD", default_std),
    )


def _build_shaped_objective(
    problem,
    cost_mode: Optional[str] = None,
    reg_u: Optional[float] = None,
    reg_smooth: Optional[float] = None,
    reg_curv: Optional[float] = None,
    view_weights: Optional[Sequence[float]] = None,
) -> Tuple[Optional[ShapedObjective], dict]:
    cm = os.environ.get("PLAN_COST_MODE", "native").strip().lower() if cost_mode is None else cost_mode
    ru = core.env("PLAN_REG_U", 0.0) if reg_u is None else float(reg_u)
    rs = core.env("PLAN_REG_SMOOTH", 0.0) if reg_smooth is None else float(reg_smooth)
    rc = core.env("PLAN_REG_CURV", 0.0) if reg_curv is None else float(reg_curv)
    if cm == "native" and ru <= 0.0 and rs <= 0.0 and rc <= 0.0 and view_weights is None:
        return None, {}
    z0_raw = core.extract_obs_features(problem.wm_state, problem.device)
    w_t = (
        torch.tensor(list(view_weights), dtype=torch.float32, device=problem.device)
        if view_weights is not None
        else problem.score.w
    )
    embed_dim = int(getattr(problem.score, "embed_dim", 1))
    pw = getattr(problem.score, "pw", None)
    obj = ShapedObjective(
        goal_raw=problem.score.goal,
        view_weights=w_t,
        embed_dim=embed_dim,
        z0_raw=z0_raw,
        cost_mode=cm,
        reg_u=ru,
        reg_smooth=rs,
        reg_curv=rc,
        pw=pw,
    )
    meta = dict(cost_mode=cm, reg_u=ru, reg_smooth=rs, reg_curv=rc)
    return obj, meta


def _refine_elites(problem, R, domain, prop, selected, gn_cfg, max_rollouts, t0, obj):
    """GN from each selected proposal elite, the rollouts left shared among them; returns the best (X, J, sims), the
    totals of GN iterations and accepted steps, the step lengths taken and the trace."""
    best_X, best_J, best_S = prop.elite_X[0], float(prop.elite_J[0].item()), prop.elite_S[0]
    total_gn_iters, total_accepted = 0, 0
    combined_alphas: List[float] = []
    combined_trace = list(prop.trace)
    rollouts_so_far = prop.rollouts_used
    for m_idx, e_idx in enumerate(selected):
        remaining = max_rollouts - rollouts_so_far
        if remaining <= 0:
            break
        share = max(1, remaining // max(1, len(selected) - m_idx))
        sub_cfg = GNConfig(**{**gn_cfg.__dict__, "max_rollouts": share})
        init_state = (
            prop.elite_X[e_idx], prop.elite_F[e_idx : e_idx + 1],
            float(prop.elite_J[e_idx].item()), prop.elite_S[e_idx],
        )
        res = gn_fd_optimize(
            problem, R, domain, sub_cfg, init_state=init_state,
            rollout_getter=lambda: core.ROLLOUTS, t0=t0, obj=obj,
        )
        rollouts_so_far += res.rollouts_used
        total_gn_iters += res.gn_iters
        total_accepted += res.accepted
        combined_alphas.extend(res.alpha_hist)
        for r_cnt, j_val, dt in res.trace:
            combined_trace.append((r_cnt, min(best_J, j_val), dt))
        if res.best_J < best_J:
            best_J, best_X, best_S = res.best_J, res.best_X, res.best_S
    return best_X, best_J, best_S, total_gn_iters, total_accepted, combined_alphas, combined_trace


def plan_gn_fd(problem, x0):
    R, domain = len(x0), problem.domain
    cfg = _gn_config(default_iters=6 if R == 1 else 4)
    obj, obj_meta = _build_shaped_objective(problem)
    res = gn_fd_optimize(
        problem, R, domain, cfg, warm=x0.detach().float().cpu(),
        rollout_getter=lambda: core.ROLLOUTS,
        obj=obj,
    )
    core.EXTRA.update(
        J_warm=res.J_warm,
        J_best=res.best_J,
        gn_iters=res.gn_iters,
        accepted=res.accepted,
        fd_step=cfg.fd_step,
        fd_mode=cfg.fd_mode,
        loss=cfg.loss,
        domain=domain.label(),
        stop_reason=res.stop_reason,
        alphas=res.alpha_hist,
        step_alphas=list(cfg.step_alphas),
        seq_calls=res.seq_calls,
        raw_step_norms=res.raw_step_norms,
        exec_step_norms=res.exec_step_norms,
        eff_extrap_ratio=res.eff_extrap_ratio,
        alpha_ge4_frac=res.alpha_ge4_frac,
        trace=res.trace,
        **obj_meta,
    )
    return res.best_X, res.best_S


def plan_cem_gn(problem, x0):
    R, domain = len(x0), problem.domain
    t0 = time.time()
    prop_cfg = _proposal_config(domain, problem.kw, default_top_m=1)
    gn_cfg = _gn_config(default_iters=4 if R == 1 else 3)
    obj, obj_meta = _build_shaped_objective(problem)

    prop = coarse_proposal(
        problem, R, domain, prop_cfg, warm=x0.detach().float().cpu(),
        keep_top_k=max(8, prop_cfg.top_m),
        max_rollouts=gn_cfg.max_rollouts,
        rollout_getter=lambda: core.ROLLOUTS,
        t0=t0,
        obj=obj,
    )
    selected = select_diverse_elites(
        prop.elite_X, prop.elite_J,
        top_m=prop_cfg.top_m,
        pool_k=min(8, len(prop.elite_X)),
        min_dist=prop_cfg.diverse_min_dist,
    )
    best_X, best_J, best_S, gn_iters, accepted, alphas, trace = _refine_elites(
        problem, R, domain, prop, selected, gn_cfg, gn_cfg.max_rollouts, t0, obj)
    core.EXTRA.update(
        J_warm=prop.J_warm,
        J_proposal=float(prop.elite_J[0].item()),
        J_best=best_J,
        gn_iters=gn_iters,
        accepted=accepted,
        fd_step=gn_cfg.fd_step,
        fd_mode=gn_cfg.fd_mode,
        loss=gn_cfg.loss,
        domain=domain.label(),
        proposal_n=prop_cfg.proposal_n,
        proposal_iters=prop_cfg.proposal_iters,
        top_m=len(selected),
        alphas=alphas,
        step_alphas=list(gn_cfg.step_alphas),
        trace=trace,
        **obj_meta,
    )
    return best_X, best_S


def plan_cem_lbfgs(problem, x0):
    R, domain = len(x0), problem.domain
    t0 = time.time()
    K = core.env("PLAN_K", 4)
    prop_cfg = _proposal_config(domain, problem.kw, default_top_m=K)

    prop = coarse_proposal(
        problem, R, domain, prop_cfg, warm=x0.detach().float().cpu(),
        keep_top_k=max(K, prop_cfg.proposal_elites),
        rollout_getter=lambda: core.ROLLOUTS,
        t0=t0,
    )
    k_eff = min(K, len(prop.elite_X))
    return shooting.run_grad_shooting(
        "lbfgs", problem, x0,
        init_X=prop.elite_X[:k_eff],
        default_k=4,
        baseline=(prop.elite_X[0], float(prop.elite_J[0].item()), prop.elite_S[0]),
        j_warm_override=prop.J_warm,
        trace_prefix=prop.trace,
        t0=t0,
        extra_fields=dict(
            J_proposal=float(prop.elite_J[0].item()),
            proposal_n=prop_cfg.proposal_n,
            proposal_iters=prop_cfg.proposal_iters,
            top_k=k_eff,
        ),
    )


def plan_cem_box(problem, x0):
    R, domain, kw = len(x0), problem.domain, problem.kw
    obj, obj_meta = _build_shaped_objective(problem)

    raw_std = float(kw.get("robot_init_std", 0.3))
    default_std = min(raw_std, 0.7 * domain.radius)
    default_pop = int(kw.get("samples", 16)) * int(kw.get("num_batches", 4))
    default_iters = int(kw.get("cem_steps", 4))
    default_elites = int(kw.get("cutoff", max(1, default_pop // 8)))

    max_rollouts_env = os.environ.get("PLAN_MAX_ROLLOUTS", "").strip()
    max_rollouts = int(max_rollouts_env) if max_rollouts_env else None

    cfg = CEMBoxConfig(
        cem_iters=core.env("PLAN_CEM_ITERS", default_iters),
        pop_size=core.env("PLAN_CEM_SAMPLES", default_pop),
        elites=core.env("PLAN_CEM_ELITES", default_elites),
        init_std=core.env("PLAN_INIT_STD", default_std),
        momentum_mean=float(kw.get("momentum_mean", 0.0)),
        momentum_std=float(kw.get("momentum_std", 0.7)),
        max_rollouts=max_rollouts,
    )
    res = cem_box_optimize(
        problem, R, domain, cfg, warm=x0.detach().float().cpu(),
        rollout_getter=lambda: core.ROLLOUTS,
        obj=obj,
    )
    core.EXTRA.update(
        J_warm=res.J_warm,
        J_elite=res.J_elite,
        J_best=res.J_best,
        cem_iters=len(res.iter_means),
        pop_size=cfg.pop_size,
        elites=min(cfg.elites, cfg.pop_size),
        init_std=cfg.init_std,
        domain=domain.label(),
        trace=res.trace,
        **obj_meta,
    )
    # the elite mean of the last iteration, and its per-view similarity averaged over the elites (as cem() returns)
    return res.iter_means[-1], res.iter_rewards[-1]


_h_gn_step0_jv0: List[Optional[float]] = [None]


def plan_h_gn(problem, x0):
    """H-JEPA-inspired test-time coarse-to-fine planner (zero simulator privilege). Searches its own balls, not the
    call's domain.

    - Measures current-frame View-0 native distance J_v0_init = |z_{0,v=0} - G_{v=0}|_1.
    - Uses a RELATIVE drop threshold (J_v0_init < PLAN_H_REL * J_v0_step0, default 0.80) plus
      optional minimum coarse steps (PLAN_H_MIN_COARSE, default 3) so step 0 NEVER misfires
      into greedy H=1 before clearing an obstacle; falls back to absolute PLAN_H_TAU if > 0.
    - Coarse regime: full horizon R with View-0-dominant weights (PLAN_COARSE_VW, default 1.0,0.0), calibrated
      per-step ball radius (PLAN_COARSE_R, default 0.18m), native L1 + gentle smoothness, via coarse proposal
      + Ray-GN refinement.
    - Fine regime: short-horizon H_fine=1 Dual-View (0.5,0.5) Ray-GN (ball PLAN_FINE_R, default 0.25m) to collapse
      View-0's monocular depth nullspace and lock onto the goal.
    """
    R = len(x0)
    step = int(problem.kw.get("global_step", 0))
    t0 = time.time()
    z0_raw = core.extract_obs_features(problem.wm_state, problem.device)
    J_v0_init: Optional[float] = None
    if z0_raw is not None:
        diff0 = (z0_raw[:, 0] - problem.score.goal[:, 0]).abs()
        pw = getattr(problem.score, "pw", None)
        if pw is not None:
            diff0 = diff0 * pw[:, 0].to(diff0.device)
        J_v0_init = float(diff0.mean().item())
    if step == 0 or _h_gn_step0_jv0[0] is None:
        _h_gn_step0_jv0[0] = J_v0_init

    tau_abs = core.env("PLAN_H_TAU", 0.0)
    rel_thresh = core.env("PLAN_H_REL", 0.80)
    min_coarse = core.env("PLAN_H_MIN_COARSE", 3)
    if tau_abs > 0.0:
        eff_tau = tau_abs
        use_fine = (R <= 1) or (J_v0_init is not None and J_v0_init < eff_tau)
    else:
        ref = _h_gn_step0_jv0[0]
        eff_tau = (rel_thresh * ref) if ref is not None else 0.0
        use_fine = (R <= 1) or (step >= min_coarse and J_v0_init is not None and J_v0_init < eff_tau)

    if use_fine:
        R_fine = 1
        fine_r = core.env("PLAN_FINE_R", 0.25)
        fine_dom = ActionDomain(kind="ball", radius=fine_r, box=0.0, maxnorm=fine_r, embodiment_id=None)
        V = problem.score.goal.shape[1]
        fine_obj, obj_meta = _build_shaped_objective(
            problem, cost_mode="native", reg_u=0.0, reg_smooth=0.0, reg_curv=0.0, view_weights=[1.0 / V] * V,
        )
        fine_cfg = GNConfig(
            loss=os.environ.get("PLAN_FINE_LOSS", "l1"),
            fd_mode="central",
            fd_step=core.env("PLAN_FINE_FD_STEP", 0.02),
            max_iters=core.env("PLAN_FINE_ITERS", 5),
            max_rollouts=core.env("PLAN_FINE_MAX_ROLLOUTS", 70),
            step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
        )
        res = gn_fd_optimize(
            problem, R_fine, fine_dom, fine_cfg, warm=x0[:R_fine].detach().float().cpu(),
            rollout_getter=lambda: core.ROLLOUTS,
            t0=t0,
            obj=fine_obj,
        )
        x = torch.zeros(R, 3, dtype=torch.float32)
        x[:R_fine] = res.best_X
        core.EXTRA.update(
            h_regime="fine",
            J_v0_init=J_v0_init,
            J_v0_step0=_h_gn_step0_jv0[0],
            h_tau=eff_tau,
            J_warm=res.J_warm,
            J_best=res.best_J,
            gn_iters=res.gn_iters,
            accepted=res.accepted,
            domain=fine_dom.label(),
            stop_reason=res.stop_reason,
            alphas=res.alpha_hist,
            trace=res.trace,
            **obj_meta,
        )
        return x, res.best_S

    # Coarse regime: full horizon R with View-0-dominant weights + calibrated ball + gentle smoothness
    coarse_r = core.env("PLAN_COARSE_R", 0.18)
    coarse_dom = ActionDomain(kind="ball", radius=coarse_r, box=0.0, maxnorm=coarse_r, embodiment_id=None)
    vw_str = os.environ.get("PLAN_COARSE_VW", "1.0,0.0").strip()
    vw_list = [float(x) for x in vw_str.split(",") if x.strip()]
    V = problem.score.goal.shape[1]
    if len(vw_list) != V:
        vw_list = [1.0 / V] * V
    obj, obj_meta = _build_shaped_objective(
        problem,
        cost_mode=os.environ.get("PLAN_COST_MODE", "native").strip().lower(),
        reg_u=core.env("PLAN_REG_U", 0.005),
        reg_smooth=core.env("PLAN_REG_SMOOTH", 0.015),
        reg_curv=core.env("PLAN_REG_CURV", 0.005),
        view_weights=vw_list,
    )
    top_m = core.env("PLAN_TOP_M", 2)
    max_rolls = core.env("PLAN_MAX_ROLLOUTS", 145)
    prop_cfg = ProposalConfig(
        proposal_n=core.env("PLAN_PROPOSAL_N", 48),
        proposal_iters=core.env("PLAN_PROPOSAL_ITERS", 1),
        proposal_elites=8,
        top_m=top_m,
        init_std=min(0.8 * coarse_r, 0.16),
    )
    gn_cfg = GNConfig(
        loss="l2" if (obj is not None and obj.is_cosine) else "l1",
        fd_mode=os.environ.get("PLAN_FD_MODE", "forward"),
        fd_step=core.env("PLAN_FD_STEP", 0.03),
        max_iters=core.env("PLAN_GN_ITERS", 2),
        max_rollouts=max_rolls,
        step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
    )
    prop = coarse_proposal(
        problem, R, coarse_dom, prop_cfg, warm=x0.detach().float().cpu(),
        keep_top_k=max(8, top_m),
        max_rollouts=max_rolls,
        rollout_getter=lambda: core.ROLLOUTS,
        t0=t0,
        obj=obj,
    )
    selected = select_diverse_elites(
        prop.elite_X, prop.elite_J, top_m=top_m, pool_k=min(8, len(prop.elite_X)),
    )
    best_X, best_J, best_S, gn_iters, accepted, alphas, trace = _refine_elites(
        problem, R, coarse_dom, prop, selected, gn_cfg, max_rolls, t0, obj)
    core.EXTRA.update(
        h_regime="coarse",
        J_v0_init=J_v0_init,
        J_v0_step0=_h_gn_step0_jv0[0],
        h_tau=eff_tau,
        coarse_vw=vw_list,
        J_warm=prop.J_warm,
        J_proposal=float(prop.elite_J[0].item()),
        J_best=best_J,
        gn_iters=gn_iters,
        accepted=accepted,
        domain=coarse_dom.label(),
        alphas=alphas,
        trace=trace,
        **obj_meta,
    )
    return best_X, best_S
