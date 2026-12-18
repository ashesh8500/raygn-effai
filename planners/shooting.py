"""Gradient-based shooting (adam, lbfgs): the plan optimized by backpropagation through the predictor. Each planner
is plan(problem, x0) -> (x, sims), see core.py.

The official rollout is not differentiable in two places, both patched only while differentiable() is active:
- KeyValueCache.update stores the new keys and values detached and returns the cache buffers, so attention would
  see no gradient through any key or value, not even those of the current frame. _update_with_grad does the same
  bookkeeping (pointer, eviction, key_start) without in-place writes or detaching. The context frames' keys stay
  detached, which is right: they don't depend on the plan.
- compute_new_pose (the proprio fed back to the predictor) goes through numpy. It is run on detached inputs; for
  the state-delta embodiments (new_state = pose + action) the identity gradient is added back straight-through.
  For other embodiments the pose gets no gradient (action-only: it is zero anyway).
"""

import contextlib
import math
import os
import time

import torch

if __package__:
    from . import core
else:
    import core

try:
    from app.robo_jepa import world_model as _wm_module
    from app.robo_jepa.robo_jepa.models.utils.modules import KeyValueCache
except ImportError:  # allows standalone CPU unit testing without a robo_jepa checkout
    _wm_module = None
    KeyValueCache = None

_update = KeyValueCache.update if KeyValueCache is not None else None
_compute_new_pose = _wm_module.compute_new_pose if _wm_module is not None else None


def _update_with_grad(self, new_k, new_v, layer=0, cache_size=None, update_cache=True):
    k = new_k.view(self.batch, self.num_heads, -1, self.frame_tokens, self.head_dim)
    v = new_v.view(self.batch, self.num_heads, -1, self.frame_tokens, self.head_dim)
    n = k.shape[2]
    cache_size = self.cache_len if cache_size is None else cache_size
    if not update_cache or n >= self.cache_len:
        # these branches already attend over the live new keys; what they store is only context frames
        return _update(self, new_k, new_v, layer=layer, cache_size=cache_size, update_cache=update_cache)
    keys, values = self.keys[layer], self.values[layer]
    for t in range(n):
        kt, vt = k[:, :, t : t + 1].to(keys.dtype), v[:, :, t : t + 1].to(values.dtype)
        ptr = self.pointer[layer]
        if cache_size + t < self.cache_len:  # append at the pointer
            keys = torch.cat([keys[:, :, :ptr], kt, keys[:, :, ptr + 1 :]], dim=2)
            values = torch.cat([values[:, :, :ptr], vt, values[:, :, ptr + 1 :]], dim=2)
            self.pointer[layer] += 1
        else:  # full: drop the oldest frame (the original rolls slot i <- i + 1), write at ptr - 1
            keys = torch.cat([keys[:, :, 1:], keys[:, :, :1]], dim=2)
            values = torch.cat([values[:, :, 1:], values[:, :, :1]], dim=2)
            keys = torch.cat([keys[:, :, : ptr - 1], kt, keys[:, :, ptr:]], dim=2)
            values = torch.cat([values[:, :, : ptr - 1], vt, values[:, :, ptr:]], dim=2)
            self.evicted[layer] += 1
    self.keys[layer], self.values[layer] = keys, values
    m = min(self.cache_len, cache_size + n)
    self.key_start[layer] = self.evicted[layer]
    shape = (self.batch, self.num_heads, m * self.frame_tokens, self.head_dim)
    return keys[:, :, :m].reshape(shape), values[:, :, :m].reshape(shape)


def _pose_with_grad(pose, action, embodiment_ids=None, embodiment_list=None):
    out = _compute_new_pose(pose.detach(), action.detach(), embodiment_ids, embodiment_list)
    if embodiment_ids is not None and embodiment_list is not None:
        if "state_delta" in embodiment_list[int(embodiment_ids[0, 0])]:
            K = out.shape[-1]
            live = pose[..., :K] + action[..., :K]
            out = out + (live - live.detach()).to(out.device, out.dtype)
    return out


@contextlib.contextmanager
def differentiable(fp32=False):
    """Rollouts inside are differentiable with respect to the actions. fp32=True also turns autocast off (for use
    outside a planning call; inside one, the precision is already set, see core.fp32)."""
    patched = KeyValueCache is not None and _wm_module is not None
    if patched:
        KeyValueCache.update, _wm_module.compute_new_pose = _update_with_grad, _pose_with_grad
    try:
        with torch.enable_grad(), (torch.autocast("cuda", enabled=False) if fp32 else contextlib.nullcontext()):
            yield
    finally:
        if patched:
            KeyValueCache.update, _wm_module.compute_new_pose = _update, _compute_new_pose


# ── smooth maps from R^3 onto the domain, so that the optimizers see an unconstrained problem ──────────


def _to_ball(U, r):
    """R^3 -> the open ball of radius r, smooth and one-to-one: the norm bound (cem()'s maxnorm) without projection,
    so that L-BFGS sees an unconstrained problem."""
    return r * U / torch.sqrt(1 + (U * U).sum(-1, keepdim=True))


def _from_ball(X, r):
    y = X / r
    y = y * (0.99 / y.norm(dim=-1, keepdim=True).clamp(min=0.99))  # strictly inside the ball
    return y / torch.sqrt(1 - (y * y).sum(-1, keepdim=True))


def _to_box(U, b):
    """R^3 -> (-b, b)^3 via smooth per-coordinate b * tanh(U) so Adam and L-BFGS see an unconstrained problem
    inside the action box (avoiding the zero-gradient clamp dead zone)."""
    return b * torch.tanh(U)


def _from_box(X, b, max_ratio=0.995):
    """Inverse of _to_box, clamped strictly inside (-b, b) so atanh stays finite with non-vanishing sech^2."""
    y = (X / b).clamp(-max_ratio, max_ratio)
    return torch.atanh(y)


# ── the planners ───────────────────────────────────────────────────────────────────────────────────────


def run_grad_shooting(method, problem, x0, init_X=None, default_k=8, baseline=None, j_warm_override=None,
                      trace_prefix=None, t0=None, extra_fields=None):
    """Minimize PLAN_LOSS (default the squared-error J2) over the translations of the plan, X [K, R, 3], by Adam or
    L-BFGS (method), through the predictor. K candidates start from the previous plan x0 and K-1 Gaussian
    perturbations of it, or from init_X (cem_lbfgs); the domain is built in smoothly (_to_box, _to_ball). Returns
    (X, sims) of the lowest-J candidate seen at any evaluation (by J, the l1 cost, whatever the loss), or baseline
    (X, J, sims) if that is lower."""
    loss_name = os.environ.get("PLAN_LOSS", "l2")
    if loss_name not in ("l1", "l2"):
        raise ValueError(f"PLAN_LOSS={loss_name}: l1 or l2")

    dev, R, domain = problem.device, len(x0), problem.domain

    K = core.env("PLAN_K", default_k)
    iters = core.env("PLAN_ITERS", 10 if method == "lbfgs" else 20)
    lr = core.env("PLAN_LR", 1.0 if method == "lbfgs" else 0.1)
    raw_std0 = float(problem.kw.get("robot_init_std", 0.05))
    default_std0 = min(raw_std0, 0.7 * domain.radius) if domain.is_box else raw_std0
    std0 = core.env("PLAN_INIT_STD", default_std0)
    chunk, scale = core.env("PLAN_GRAD_CHUNK", 4), core.env("PLAN_LOSS_SCALE", 4096.0)

    warm = domain.project_torch(x0.float().cpu())

    if init_X is not None:
        X0 = domain.project_torch(init_X.detach().float().cpu())
        K = len(X0)
    else:
        X0 = warm.expand(K, R, 3).clone()
        if K > 1:
            X0[1:] += std0 * torch.randn(K - 1, R, 3)  # the generators are seeded per call (make_planner)
        X0 = domain.project_torch(X0)

    to_dom = (lambda u: _to_box(u, domain.radius)) if domain.is_box else (lambda u: _to_ball(u, domain.radius))
    from_dom = (lambda x: _from_box(x, domain.radius)) if domain.is_box else (lambda x: _from_ball(x, domain.radius))
    U = from_dom(X0).to(dev).requires_grad_(True)

    best_J, best_X = torch.full((K,), math.inf), to_dom(U.detach()).float().cpu()
    best_S = torch.zeros(K, problem.score.goal.shape[1])
    stats = dict(evals=0, nonfinite=0, J_warm=j_warm_override)  # J_warm: J of warm start before any step
    trace = list(trace_prefix) if trace_prefix else []
    t_start = time.time() if t0 is None else t0
    base_J = float(baseline[1]) if baseline is not None else math.inf

    def keep(i, X, F, J):  # remember each candidate's best point
        J, X = J.detach().float().cpu(), X.detach().float().cpu()
        if stats["J_warm"] is None and i == 0:
            stats["J_warm"] = float(J[0])
        better = J < best_J[i : i + len(J)]
        best_J[i : i + len(J)][better] = J[better]
        best_X[i : i + len(J)][better] = X[better]
        best_S[i : i + len(J)][better] = problem.score.per_view_sims(F.detach()).float().cpu()[better]

    def closure():
        stats["evals"] += 1
        grad, total = torch.zeros_like(U), 0.0
        for i in range(0, K, chunk):
            with differentiable():
                X = to_dom(U[i : i + chunk])
                F = problem.features(X)
                J = problem.score.J(F)
                loss = problem.score.J2(F) if loss_name == "l2" else J
                # autograd.grad, not backward(): no gradient is computed for (or left on) the model's weights
                (g,) = torch.autograd.grad(loss.sum() * scale, U)
            core.BACKWARDS += len(J)
            g = g / scale
            bad = ~torch.isfinite(g)
            if bad.any():
                stats["nonfinite"] += int(bad.any(-1).any(-1).sum())
                g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            grad += g
            keep(i, X, F, J)
            total += loss.sum().item()
            del F, J, loss, g
        U.grad = grad
        trace.append((core.ROLLOUTS, min(base_J, float(best_J.min())), round(time.time() - t_start, 3)))
        return torch.tensor(total)

    if method == "adam":
        opt = torch.optim.Adam([U], lr=lr)
        for _ in range(iters):
            opt.zero_grad()
            closure()
            opt.step()
    else:
        opt = torch.optim.LBFGS(
            [U], lr=lr, max_iter=iters, history_size=core.env("PLAN_HISTORY", 20),
            line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-9,
        )
        opt.step(closure)
    with torch.no_grad():  # the last step's point has not been scored yet
        for i in range(0, K, chunk):
            X = to_dom(U[i : i + chunk])
            F = problem.features(X)
            keep(i, X, F, problem.score.J(F))

    k = int(best_J.argmin())
    chosen_J, chosen_X, chosen_S = float(best_J[k]), best_X[k], best_S[k]
    if baseline is not None and base_J < chosen_J:
        chosen_X, chosen_J, chosen_S = baseline[0].detach().float().cpu(), base_J, baseline[2].detach().float().cpu()

    trace.append((core.ROLLOUTS, chosen_J, round(time.time() - t_start, 3)))
    core.EXTRA.update(J_best=chosen_J, loss=loss_name, domain=domain.label(), init_std=std0, trace=trace, **stats)
    if extra_fields:
        core.EXTRA.update(extra_fields)
    return chosen_X, chosen_S


def plan_adam(problem, x0):
    return run_grad_shooting("adam", problem, x0)


def plan_lbfgs(problem, x0):
    return run_grad_shooting("lbfgs", problem, x0)
