"""3D zoomed exhaustive grid oracle for H=1 model-ceiling decomposition.

Minimizes the frozen world-model objective `problem.score.J(F)` (which automatically respects
`PLAN_PATCH_POW` patch weights and `view_weights`) over a single-step 3D translation domain `C`
(`ActionDomain`: box `[-r, r]^3` or L2 ball `||u||_2 <= r`) via multi-level zoomed Cartesian grids.

Separates Optimizer Gap (`J(u_planner) - J(u_oracle)`) from Frozen World-Model Ceiling
(`reward(u_oracle)`) on H=1 benchmarks without any simulator privilege.

Environment variables:
    GRID_N       Grid points per axis at each zoom level (default 5 -> 5^3 = 125 pts/level).
    GRID_LEVELS  Number of zoom levels (default 3 -> <= 375 rollouts/call; level 0 spans
                 [-r, r]^3, level l re-centers at the best point found so far with half-width
                 r / 2^l, yielding 1.25 cm final spacing on r = 0.10 m).
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import torch

if __package__:
    from . import core
else:
    import core


def _dedup_points(pts: torch.Tensor, tol: float = 1e-6) -> torch.Tensor:
    """Drop near-duplicate 3D candidates [M, 1, 3] within Euclidean distance `tol`, preserving order."""
    if pts.shape[0] <= 1:
        return pts
    flat = pts[:, 0, :].float()  # [M, 3]
    dists = torch.cdist(flat, flat)  # [M, M]
    earlier_dup = torch.tril(dists < tol, diagonal=-1)
    keep = ~earlier_dup.any(dim=1)
    return pts[keep]


def _build_level_grid(
    center: torch.Tensor,
    half_l: float,
    domain: core.ActionDomain,
    grid_n: int,
) -> Tuple[torch.Tensor, float]:
    """Build one zoomed N^3 grid around `center` [3], clamped to [-r, r]^3 and projected onto `domain`.

    Returns:
        X_level:         [M, 1, 3] CPU float32 feasible candidates (M == N^3 on box; M <= N^3 on ball).
        max_axis_space:  worst-case per-axis grid spacing (meters) before ball projection.
    """
    r = float(domain.radius)
    axis_coords: List[torch.Tensor] = []
    axis_spacings: List[float] = []
    for a in range(3):
        c_a = float(center[a].item())
        lo_a = max(-r, c_a - half_l)
        hi_a = min(r, c_a + half_l)
        axis_coords.append(torch.linspace(lo_a, hi_a, grid_n, dtype=torch.float32))
        axis_spacings.append((hi_a - lo_a) / float(grid_n - 1))

    gx, gy, gz = torch.meshgrid(axis_coords[0], axis_coords[1], axis_coords[2], indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 1, 3)  # [N^3, 1, 3] CPU float32
    pts = domain.project_torch(pts)
    if not domain.is_box and pts.shape[0] <= 4096:
        pts = _dedup_points(pts, tol=1e-6)
    return pts, max(axis_spacings)


def plan_grid_oracle(problem, x0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """3D zoomed exhaustive grid search over `problem.domain` for H=1 (R=1).

    Matches `planners.py`'s `PLANNERS` signature: `plan(problem, x0) -> (x, sims)`.
    Raises `ValueError` if called on multi-step horizons `R != 1`.
    """
    if x0.ndim != 2 or x0.shape[1] != 3:
        raise ValueError(f"plan_grid_oracle expects x0 of shape [1, 3], got {tuple(x0.shape)}")
    R = int(x0.shape[0])
    prob_R = int(getattr(problem, "R", R))
    if R != 1 or prob_R != 1:
        raise ValueError(
            f"plan_grid_oracle only supports H=1 (R=1, 3D translation), got R={R} "
            f"(problem.R={prob_R}); an exhaustive 3R-dimensional grid is intractable."
        )

    grid_n = core.env("GRID_N", 5)
    grid_levels = core.env("GRID_LEVELS", 3)
    if grid_n < 2:
        raise ValueError(f"GRID_N must be >= 2, got {grid_n}")
    if grid_levels < 1:
        raise ValueError(f"GRID_LEVELS must be >= 1, got {grid_levels}")

    domain = problem.domain
    half_0 = float(domain.radius)
    t_start = time.time()

    center = torch.zeros(3, dtype=torch.float32)
    best_X: Optional[torch.Tensor] = None
    best_F: Optional[torch.Tensor] = None
    best_J = math.inf
    seq_calls = 0
    final_spacing_m = 0.0
    trace: List[Tuple[int, float, float]] = []

    for level in range(grid_levels):
        half_l = half_0 / (2.0 ** level)
        X_level, spacing_m = _build_level_grid(center, half_l, domain, grid_n)
        final_spacing_m = spacing_m

        X_dev = X_level.to(device=problem.device, dtype=torch.float32)
        try:
            with torch.no_grad():
                F_level = problem.features(X_dev)
                J_level = problem.score.J(F_level).detach().float().cpu()
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"[grid_oracle] CUDA OOM at level={level} (batch={tuple(X_level.shape)}, "
                f"GRID_N={grid_n}, GRID_LEVELS={grid_levels}): {exc}",
                flush=True,
            )
            raise
        seq_calls += 1

        J_clean = torch.where(torch.isfinite(J_level), J_level, torch.full_like(J_level, math.inf))
        idx_best = int(J_clean.argmin().item())
        level_best_J = float(J_clean[idx_best].item())
        if level_best_J < best_J:
            best_J = level_best_J
            best_X = X_level[idx_best].clone()  # [1, 3] CPU float32
            # Clone the single winning row so the full [N^3, V, D] feature buffer frees immediately
            best_F = F_level[idx_best : idx_best + 1].detach().clone()
        del F_level

        if best_X is not None:
            center = best_X[0]

        trace.append((core.ROLLOUTS, best_J, round(time.time() - t_start, 3)))
        core.TRACE.append((core.ROLLOUTS, best_J))

    if best_X is None or best_F is None or not math.isfinite(best_J):
        raise RuntimeError(
            "plan_grid_oracle: all evaluated grid candidates produced non-finite cost J"
        )

    with torch.no_grad():
        best_S = problem.score.per_view_sims(best_F)[0].detach().float().cpu()

    best_norm_m = float(best_X.double().norm().item())
    core.EXTRA.update(
        grid_levels=int(grid_levels),
        grid_n=int(grid_n),
        grid_final_spacing_m=float(final_spacing_m),
        grid_best_J=float(best_J),
        grid_best_norm_m=float(best_norm_m),
        seq_calls=int(seq_calls),
        J_best=float(best_J),
        domain=domain.label(),
        trace=trace,
    )
    return best_X, best_S
