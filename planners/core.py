"""What every planner shares: the planning problem of one call, its cost, the rollouts, the action domain.

A planner is a function plan(problem, x0) -> (x, sims) (see planners.py):
    problem.features(X)   plans X [N, R, 3] (the translation of each of R steps) -> features of the last predicted
                          step [N, V, D], counted in ROLLOUTS
    problem.score.J(F)    the cost cem() minimizes: the view-weighted mean l1 distance between those features and the
                          goal features (lower is better), patch-weighted when PLAN_PATCH_POW is set
    problem.domain        the set each step's translation is searched in (action_domain); problem.box and
                          problem.maxnorm are the same set as project() takes it
    problem.kw            the client's keyword arguments of the call (samples, cem_steps, robot_init_std, ...)
    x0 [R, 3]             the client's previous plan, shifted, padded with zeros (not projected)
    x [R, 3]              the plan found; sims [V] the per-view similarity of its features (higher is better), or
                          None if the planner did not roll x out itself
Each iteration may append (rollouts so far, J) to TRACE, and planner-specific numbers go into EXTRA; both end up in
the call's PLAN_LOG line.

The world model only sees translation inside a box: with the franka_omron embodiment (EMBODIMENT=2: Reach and
ObjectReach) the preprocessor divides each world-model step's action by 0.05 m and clips it to [-1, 1]
(embodiment_preprocessing.py). So J is flat in any coordinate beyond +-0.05 * action_repeat, and its derivative there
is zero. The planners therefore search that box per step. The state-delta embodiment (EMBODIMENT=3: ObstacleReach and
ObjectPush) passes metres through unclipped, so there the only bound is cem()'s maxnorm ball.
"""

import contextlib
import math
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

try:
    from app.robo_jepa.embodiment_preprocessing import _ROBOCASA_OSC_POS_MAX as BOX  # 0.05, see the docstring
    from app.robo_jepa.mpc import mpc_utils
except ImportError:  # allows standalone CPU unit testing without a robo_jepa checkout
    BOX = 0.05  # _ROBOCASA_OSC_POS_MAX
    mpc_utils = None

ROLLOUTS = 0  # predictor rollouts spent by the planners in the current call
TRACE = []  # (rollouts so far, J) after each iteration of the current call
BACKWARDS = 0  # of them, rollouts also differentiated (a backward pass costs about two forward ones)
EXTRA = {}  # planner-specific numbers for the current call's PLAN_LOG line


def env(name, default):
    return type(default)(os.environ.get(name, default))


def fp32():
    """PLAN_FP32=1 (default): the planner's rollouts run in fp32, the fp16 KV cache cast up (see _rollout). 0: under
    the client's fp16 autocast, as cem() runs."""
    return torch.autocast("cuda", enabled=False) if env("PLAN_FP32", 1) else contextlib.nullcontext()


# ── rollouts and the cost ──────────────────────────────────────────────────────────────────────────────


def _rollout(wm_state, a, step_func, device, use_cache, repeat, every=False):
    """actions [n, R, 7] -> features of the last predicted step, [n, V, D] in fp32 (every=True: of every plan step,
    concatenated along the last axis, [n, V, R*D]), in one batch."""
    # Transfer B=1 context once to GPU, then repeat in HBM rather than repeating on CPU and copying N× over PCIe.
    history = wm_state.to(device).repeat(len(a))  # repeat() casts features to fp32
    if history.cache is not None and not torch.is_autocast_enabled("cuda"):
        # the KV cache was filled under fp16 autocast; in an fp32 region its fp16 keys would meet fp32 queries
        c = history.cache
        c.keys, c.values, c.dtype = [k.float() for k in c.keys], [v.float() for v in c.values], torch.float32
    steps = []
    batch_arg = max(len(a), 100)
    for h in range(a.shape[1]):
        for _ in range(repeat):
            state, history = step_func(
                a[:, h : h + 1] / repeat, history, no_grad=True, device=device, use_cache=use_cache, batch=batch_arg
            )
        steps.append(state.flatten(3, 5)[:, 0].float().to(device))
    del history
    return torch.cat(steps, -1) if every else steps[-1]


def rollout_features(wm_state, actions, step_func, device, use_cache, repeat=1, count=True, every=False):
    """actions [N, R, 7] -> features of the last predicted step, [N, V, D] in fp32, in batches of PLAN_CHUNK. Each
    action is applied as `repeat` world-model steps of action / repeat, as cem() does with action_repeat. every=True:
    the features of every plan step instead, concatenated along the last axis, [N, V, R*D] (make_planner's per-step
    log)."""
    global ROLLOUTS
    chunk = env("PLAN_CHUNK", 32)
    outs = [_rollout(wm_state, actions[i : i + chunk], step_func, device, use_cache, repeat, every)
            for i in range(0, len(actions), chunk)]
    if count:
        ROLLOUTS += len(actions)
    return torch.cat(outs)


def patch_weights(wm_state, goal_features, q):
    """Patch weighting (PLAN_PATCH_POW=q): weight each patch by how much it must change from the episode's first
    observation o_0 to the goal g, w_vp = d_vp^q / mean_p d_vp^q with d_vp = mean_c |g - o_0|, so the mean weight is 1
    in each view and J keeps its scale. On ObjectPush the arm's patches, the same at the start and in the goal (the
    goal image shows the arm at its start pose), lose their weight and the object's gain it; where the arm itself
    must move (Reach), its patches keep theirs. Returns [V, P]."""
    g = goal_features[:, 0].float()  # [1, V, H, W, C]
    o = wm_state.features[:, -1].float().to(g.device)  # the latest observation's features, [1, V, H, W, C]
    d = (g - o).abs().mean(-1).flatten(2)[0] ** q  # [V, P]
    return d / d.mean(-1, keepdim=True).clamp_min(1e-12)


def patch_l1(patch_w, goal_features):
    """cem()'s objective with patch weighting: Scorer's weighted l1, per view, as mpc_utils.l1 returns it."""
    D = goal_features.flatten(3, 5).shape[-1]
    w = patch_w.float().repeat_interleave(D // patch_w.shape[1], dim=1)[None, None]  # [1, 1, V, D]

    def objective(goal, state):  # cem() calls objective(goal [1, 1, V, D], state [samples, 1, V, D])
        return -(torch.abs(goal - state) * w.to(state.device)).mean(-1)

    return objective


class Scorer:
    """J (l1) for one planning problem, as cem() scores its samples, and the scaled residual of the l2 cost. patch_w
    [V, P]: per-patch weights (patch_weights), applied to every channel of a patch in J, J2, the sims and the
    residual; None: unweighted."""

    def __init__(self, goal_features, view_weights, device, patch_w=None):
        self.embed_dim = int(goal_features.shape[-1]) if goal_features.ndim >= 6 else 1
        self.goal = goal_features.flatten(3, 5)[:, 0].float().to(device)  # [1, V, D]
        V, D = self.goal.shape[1:]
        w = torch.full((V,), 1.0 / V) if view_weights is None else torch.tensor(view_weights, dtype=torch.float32)
        self.w = w.to(device)
        self.s = (self.w / D).sqrt()[None, :, None]  # residual scale, so that ||r||^2 = sum_v w_v mean (f - g)^2
        self.pw = None
        if patch_w is not None:  # features are flattened (H, W, C), so each patch is C consecutive entries
            self.pw = patch_w.float().to(device).repeat_interleave(D // patch_w.shape[1], dim=1)[None]  # [1, V, D]
            self.s = self.s * self.pw.sqrt()

    def _err(self, F, f):  # f(F - g) per entry, patch-weighted
        e = f(F - self.goal)
        return e if self.pw is None else e * self.pw

    def J(self, F):  # [N]
        return (self._err(F, torch.abs).mean(-1) * self.w).sum(-1)

    def J2(self, F):  # [N], the squared-error counterpart of J (the gradient planners' PLAN_LOSS=l2)
        return (self._err(F, torch.square).mean(-1) * self.w).sum(-1)

    def per_view_sims(self, F):  # [N, V], what cem() returns as rewards (higher is better)
        return -self._err(F, torch.abs).mean(-1)

    def residual(self, F):  # [N, V*D]; ||r||^2 = the l2 cost
        return ((F - self.goal) * self.s).flatten(1)


def extract_obs_features(wm_state, device):
    """Extract current observation features [1, V, D] in fp32 from wm_state if available, else None."""
    feats = getattr(wm_state, "features", None)
    if feats is None or not isinstance(feats, torch.Tensor):
        return None
    if feats.ndim == 6:
        # [B, T, V, H_p, W_p, C] -> last context frame [1, V, D]
        return feats[:1, -1].flatten(2, 4).float().to(device)
    if feats.ndim == 3:
        return feats[:1].float().to(device)
    return None


# ── plans ──────────────────────────────────────────────────────────────────────────────────────────────


def to_actions(X):
    """translation [N, R, 3] -> planner actions [N, R, 7] (rotation and gripper zero, as in translation_only)."""
    return torch.cat([X, torch.zeros(*X.shape[:2], 4, device=X.device)], dim=-1)


def project(X, box, maxnorm):
    """onto the box [-box, box] per coordinate, intersected with the ball of radius maxnorm."""
    X = X.clamp(-box, box)
    n = X.norm(dim=-1, keepdim=True)
    return torch.where(n < maxnorm, X, X / n * maxnorm)


def previous_plan(prev_actions, R, device):
    """x0 [R, 3]: the client's previous plan (prev_actions, already shifted by the client), padded with zeros."""
    x = torch.zeros(R, 3, device=device)
    if prev_actions is not None and len(prev_actions):
        k = min(len(prev_actions), R)
        x[:k] = prev_actions[:k, :3].to(device)
    return x


def finite_difference_features(problem, x, eps):
    """features at c + eps e_j and c - eps e_j for every coordinate j: two [n, V, D] tensors. The centre c is x
    pulled inside the box by eps, so that no difference straddles the clipping kink at the box edge."""
    n = x.numel()
    c = x.clamp(-problem.box + eps, problem.box - eps).flatten()
    E = torch.eye(n, device=x.device) * eps
    X = torch.cat([c + E, c - E]).view(2 * n, *x.shape)
    F = problem.features(X)
    return F[:n], F[n:]


# ── the action domain ──────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ActionDomain:
    """Convex per-step translation constraint set C subseteq R^{R x 3}.

    - kind == "box":  each step satisfies ||u_h||_inf <= radius  (i.e. [-radius, radius]^3).
    - kind == "ball": each step satisfies ||u_h||_2   <= radius  (per-step L2 ball).
    """

    kind: str
    radius: float
    box: float = 0.0
    maxnorm: float = 0.3
    embodiment_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.kind not in ("box", "ball"):
            raise ValueError(f"Unknown domain kind: {self.kind!r} (expected 'box' or 'ball')")
        if not (math.isfinite(self.radius) and self.radius > 0.0):
            raise ValueError(f"Domain radius must be positive and finite, got {self.radius}")

    @property
    def is_box(self) -> bool:
        return self.kind == "box"

    def label(self) -> str:
        return f"{self.kind}({self.radius:g})"

    def project_torch(self, X: torch.Tensor) -> torch.Tensor:
        """Exact Euclidean projection of X [..., 3] onto C."""
        if self.is_box:
            return X.clamp(-self.radius, self.radius)
        norms = X.norm(dim=-1, keepdim=True)
        scale = self.radius / norms.clamp(min=self.radius)
        return X * scale

    def project_numpy(self, X: np.ndarray) -> np.ndarray:
        """Exact Euclidean projection of X [..., 3] or flat [3R] onto C."""
        flat = X.ndim == 1
        arr = X.reshape(-1, 3) if flat else X
        if self.is_box:
            out = np.clip(arr, -self.radius, self.radius)
        else:
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            scale = np.where(norms > self.radius, self.radius / np.maximum(norms, 1e-30), 1.0)
            out = arr * scale
        return out.reshape(-1) if flat else out

    def contains_numpy(self, X: np.ndarray, tol: float = 1e-9) -> bool:
        """Return True iff every 3D step of X lies inside C within tol."""
        arr = X.reshape(-1, 3)
        if self.is_box:
            return bool(np.all(np.abs(arr) <= self.radius + tol))
        return bool(np.all(np.linalg.norm(arr, axis=-1) <= self.radius + tol))


def _extract_int_id(val):
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        return int(val.reshape(-1)[0].item()) if val.numel() > 0 else None
    if isinstance(val, (list, tuple, np.ndarray)):
        return int(np.asarray(val).reshape(-1)[0]) if len(val) > 0 else None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def detect_embodiment_id(world_model=None, wm_state=None, kw=None):
    """The embodiment id: EMBODIMENT (run_task.sh exports it), else the one the call, the state or the model
    carries; None if none does."""
    candidates = (
        os.environ.get("EMBODIMENT"),
        kw.get("embodiment_id") if kw else None,
        getattr(wm_state, "embodiment_ids", None),
        getattr(wm_state, "embodiment_id", None),
        getattr(world_model, "embodiment_id", None),
        getattr(world_model, "embodiment_ids", None),
    )
    for c in candidates:
        eid = _extract_int_id(c)
        if eid is not None:
            return eid
    return None


def action_domain(maxnorm, repeat, embodiment=None):
    """The set every planner searches each step's translation in, one rule for all:
    PLAN_IGNORE_BOX=1: ignore the embodiment clipping box and use the ball of radius PLAN_BALL_R (default maxnorm).
    PLAN_BOX=b > 0: the box [-b, b]^3. PLAN_BOX=0: the ball of radius PLAN_BALL_R (default maxnorm, cem()'s bound).
    Unset: on the unclipped embodiment 3 that ball; otherwise the box the model sees, 0.05 * action_repeat."""
    ignore_raw = os.environ.get("PLAN_IGNORE_BOX", "").strip().lower()
    if ignore_raw not in ("", "0", "false", "no"):
        b = 0.0
    else:
        raw = os.environ.get("PLAN_BOX", "").strip()
        if raw:
            b = float(raw)
        else:
            b = 0.0 if embodiment == 3 else BOX * repeat
    if b > 0.0:
        return ActionDomain(kind="box", radius=b, box=b, maxnorm=maxnorm, embodiment_id=embodiment)
    raw = os.environ.get("PLAN_BALL_R", "").strip()
    r = float(raw) if raw and float(raw) > 0.0 else maxnorm
    return ActionDomain(kind="ball", radius=r, box=0.0, maxnorm=maxnorm, embodiment_id=embodiment)


def apply_face_extend(X, domain, face_extend=None, tol=0.002):
    """Optionally extend executed components within `tol` (2 mm) of +-box to +-face_extend.

    Active only when domain.is_box and face_extend > 0 (default PLAN_FACE_EXTEND=0.0, off).
    Applied strictly to the returned executed plan (never during optimization); returns (X_exec, extra_dict).
    """
    ext = env("PLAN_FACE_EXTEND", 0.0) if face_extend is None else float(face_extend)
    X_cpu = X.detach().float().cpu()
    if not (domain.is_box and ext > 0.0):
        return X_cpu, {}
    b = domain.radius
    pos = X_cpu >= (b - tol)
    neg = X_cpu <= (-b + tol)
    n_ext = int((pos | neg).sum().item())
    X_exec = torch.where(pos, torch.full_like(X_cpu, ext), X_cpu)
    X_exec = torch.where(neg, torch.full_like(X_cpu, -ext), X_exec)
    return X_exec, dict(
        face_extend=ext,
        face_extended_axes=n_ext,
        plan_pre_extend=X_cpu.flatten().tolist(),
    )


# ── one planning call ──────────────────────────────────────────────────────────────────────────────────


class Problem:
    """one planning call: start state, goal, how to roll actions out, and the action domain (see the docstring)."""

    def __init__(self, wm_state, goal_features, view_weights, step_func, device, use_cache, maxnorm, repeat,
                 embodiment=None, kw=None, world_model=None, patch_w=None):
        self.wm_state, self.step_func, self.device, self.use_cache = wm_state, step_func, device, use_cache
        self.repeat, self.kw, self.world_model = repeat, kw or {}, world_model
        if embodiment is None:
            embodiment = detect_embodiment_id(world_model, wm_state, kw)
        self.domain = action_domain(maxnorm, repeat, embodiment)
        # the domain as project() takes it: the box intersected with cem()'s ball, or the ball alone
        if self.domain.is_box:
            self.box, self.maxnorm = self.domain.radius, maxnorm
        else:
            self.box = self.maxnorm = self.domain.radius
        self.score = Scorer(goal_features, view_weights, device, patch_w)

    def features(self, X, count=True, every=False):  # X [N, R, 3]
        return rollout_features(self.wm_state, to_actions(X), self.step_func, self.device, self.use_cache,
                                self.repeat, count, every)


def horizon(kw):
    return min(kw.get("rollout", 3), kw.get("total_steps", 100) - kw.get("global_step", 0))


def check_call(goal_features, kw):
    """What the planners here (not cem) cannot do."""
    if isinstance(goal_features, dict):
        raise NotImplementedError("the planners here score the final goal only, not sub-goal dicts")
    if mpc_utils is not None and kw.get("objective", mpc_utils.l1) is not mpc_utils.l1:
        raise NotImplementedError("the planners here minimize J, the l1 objective (the client's --objective l1)")


def make_problem(world_model, wm_state, goal_features, kw, patch_w=None):
    """The Problem of a call with cem()'s arguments and the episode's patch weights (None: off); problem.R is its
    horizon."""
    if not kw.get("translation_only", True) or kw.get("use_gripper", False):
        raise NotImplementedError("the planners here search translation only (the client's --translation_only)")
    step_func = kw.get("step_func") or world_model.step
    problem = Problem(wm_state, goal_features, kw.get("view_weights"), step_func, kw.get("device", "cuda"),
                      kw.get("use_cache", True), kw.get("maxnorm", 0.05), kw.get("action_repeat", 1),
                      kw=kw, world_model=world_model, patch_w=patch_w)
    problem.R = horizon(kw)
    return problem
