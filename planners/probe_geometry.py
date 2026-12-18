"""Fast Stage-1 RoboJEPA world-model geometry & differentiability probe (zero training, ~5 min GPU).

Runs directly inside the RoboJEPA pod environment against an in-process resettable RoboCasa
simulator, ``WorldModel``, and ``planners._differentiable``. Evaluates three targeted diagnostics
for each requested predictor size (e.g. ``22m``, ``100m``, ``300m``):

  - **Probe A — Autodiff Parity & Scale Alignment** (H=1 emb=2 & H=5 emb=3):
      1. ``wm.step`` cached vs ``wm.forward`` uncached forward parity.
      2. ``sid_branch`` autodiff gradient vs tiny central finite differences (eps = 1e-3 m).
      3. Cosine similarity & magnitude ratio across perturbation scales
         s in {0.005, 0.01, 0.02, 0.03, 0.05} m, plus simulator-encoded finite differences
         and the exact base-frame physical distance gradient.
  - **Probe B — Goal-Free Contraction & View Asymmetry** (h = 1..5, radii 1, 3, 5, 10 cm):
      Evaluates predicted L1 cost change against both the real episode goal AND a foreign/swapped
      goal across View 0 (side), View 1 (wrist), and Native (0.5/0.5).
  - **Probe C — ObstacleReach H=5 Route Separability**:
      Executes 5 scripted 5-step trajectories (``zero``, ``straight``, ``arc_left``, ``arc_right``,
      ``arc_up``) in the simulator (resetting between each) AND rolls them through the world model,
      comparing physical d_T, realized encoded L1 cost, and predicted J_term per view.

Environment variables (or CLI flags):
    REPO    path to facebookresearch/robo_jepa clone
    MODELS  checkpoint directory holding wm-<size>/
    TASK    reach | obstacle | objreach | push (default: obstacle)
    SEEDS   comma- or space-separated setup seeds (default: 0,1)
    SIZES   comma- or space-separated model sizes (default: 22m,100m,300m)
    OUT     output directory for JSON + probe_card*.png (default: outputs/probe_geometry)

Offline plotting (no GPU / torch needed):
    python planners/probe_geometry.py --plot-only out/probe_22m.json out/probe_300m.json --out-dir out
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Pure-NumPy Geometry & Math Utilities (Torch-Free, Offline-Testable) ─────────────────────────────────

CARD_BG = "#FAF9F6"
AX_BG = "#FFFFFF"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
INK_DARK = "#0F172A"
INK_MUTED = "#475569"

VIEW_COLORS = {
    "native": "#0F172A",
    "view0": "#2563EB",
    "view1": "#DC5842",
}
SIZE_COLORS = {
    "22m": "#64748B",
    "50m": "#0891B2",
    "100m": "#D97706",
    "300m": "#059669",
    "1b": "#2563EB",
}
ROUTE_ORDER = ("zero", "straight", "arc_left", "arc_right", "arc_up")
PROBE_A_SCALES = (0.005, 0.01, 0.02, 0.03, 0.05)
PROBE_B_RADII = (0.01, 0.03, 0.05, 0.10)
PROBE_B_HORIZONS = (1, 2, 3, 4, 5)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def mag_ratio(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(np.asarray(a, dtype=np.float64).reshape(-1)))
    nb = float(np.linalg.norm(np.asarray(b, dtype=np.float64).reshape(-1)))
    if nb < 1e-12:
        return float("nan")
    return float(na / nb)


def rel_l2_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    nb = float(np.linalg.norm(b))
    if nb < 1e-12:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / nb)


def _rank_array(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(x)
    ranks = np.empty_like(x, dtype=np.float64)
    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and x[order[j]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    if len(x_arr) < 2:
        return float("nan")
    rx = _rank_array(x_arr) - _rank_array(x_arr).mean()
    ry = _rank_array(y_arr) - _rank_array(y_arr).mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def fibonacci_sphere_directions(n: int = 12) -> np.ndarray:
    """Deterministic bank of unit vectors on S^2 (6 cardinal axes + Fibonacci interior points)."""
    cardinals = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
    if n <= len(cardinals):
        return np.asarray(cardinals[:n], dtype=np.float32)
    extra = n - len(cardinals)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    pts = list(cardinals)
    for i in range(extra):
        y = 1.0 - (2.0 * (i + 0.5)) / float(extra)
        rad = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * (i + 1)
        pts.append([math.cos(theta) * rad, y, math.sin(theta) * rad])
    arr = np.asarray(pts, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr


def _clip_steps(actions: np.ndarray, maxnorm: float) -> np.ndarray:
    out = np.asarray(actions, dtype=np.float32).copy()
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    scale = np.where(norms > maxnorm, maxnorm / np.maximum(norms, 1e-12), 1.0)
    return (out * scale).astype(np.float32)


def build_scripted_routes(
    start_base: np.ndarray,
    goal_base: np.ndarray,
    *,
    obstacle_clear_xy_m: float = 0.20,
    obstacle_clear_z_m: float = 0.22,
    horizon: int = 5,
    maxnorm: float = 0.30,
) -> dict[str, np.ndarray]:
    """Construct 5 base-frame H-step trajectories for ObstacleReach separability testing.

    All four moving routes (``straight``, ``arc_left``, ``arc_right``, ``arc_up``) integrate
    geometrically from ``start_base`` to ``goal_base``; the three arcs smoothly bow around or
    over an intervening obstacle via a half-sine detour profile ``sin(pi * k / H)``.
    """
    start_base = np.asarray(start_base, dtype=np.float64).reshape(3)
    goal_base = np.asarray(goal_base, dtype=np.float64).reshape(3)
    delta = goal_base - start_base

    # Horizontal unit travel axis and ±90-deg perpendicular detour vectors in robot base XY
    xy = np.array([delta[0], delta[1], 0.0], dtype=np.float64)
    xy_norm = float(np.linalg.norm(xy))
    u_xy = xy / xy_norm if xy_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    left_dir = np.array([-u_xy[1], u_xy[0], 0.0], dtype=np.float64)
    right_dir = -left_dir
    up_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _waypoints_to_actions(detour_vec: np.ndarray) -> np.ndarray:
        wps = []
        for k in range(horizon + 1):
            frac = k / float(horizon)
            bump = math.sin(math.pi * frac)
            wps.append(start_base + frac * delta + bump * detour_vec)
        wps_arr = np.stack(wps, axis=0)
        return _clip_steps(np.diff(wps_arr, axis=0), maxnorm=maxnorm)

    return {
        "zero": np.zeros((horizon, 3), dtype=np.float32),
        "straight": _waypoints_to_actions(np.zeros(3, dtype=np.float64)),
        "arc_left": _waypoints_to_actions(obstacle_clear_xy_m * left_dir),
        "arc_right": _waypoints_to_actions(obstacle_clear_xy_m * right_dir),
        "arc_up": _waypoints_to_actions(obstacle_clear_z_m * up_dir),
    }


# ── Pod Runtime Helpers (Lazy Torch / RoboCasa Imports) ─────────────────────────────────────────────────


def _setup_pod_paths(repo_path: str) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (here, repo_path, os.path.join(repo_path, "scripts", "deployment")):
        if p and p not in sys.path:
            sys.path.insert(0, p)


def _patch_offline_torch_hub() -> None:
    """Avoid GitHub default-branch network calls on compute pods (mirrors run_client.py)."""
    import torch.hub as _hub

    orig = _hub._parse_repo_info
    if getattr(orig, "_probe_offline_patched", False):
        return

    def _offline_repo_info(github):
        if ":" in github:
            return orig(github)
        owner, name = github.split("/")
        return owner, name, "main"

    _offline_repo_info._probe_offline_patched = True  # type: ignore[attr-defined]
    _hub._parse_repo_info = _offline_repo_info

    import torch
    import torch.nn.functional as _F

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
        _orig_sdpa = _F.scaled_dot_product_attention
        if not getattr(_orig_sdpa, "_gqa_turing_patched", False):
            def _sdpa_turing_gqa(q, k, v, *args, enable_gqa=False, **kwargs):
                if enable_gqa and q.shape[1] != k.shape[1]:
                    groups = q.shape[1] // k.shape[1]
                    k = k.repeat_interleave(groups, dim=1)
                    v = v.repeat_interleave(groups, dim=1)
                    enable_gqa = False
                return _orig_sdpa(q, k, v, *args, enable_gqa=enable_gqa, **kwargs)

            _sdpa_turing_gqa._gqa_turing_patched = True  # type: ignore[attr-defined]
            _F.scaled_dot_product_attention = _sdpa_turing_gqa


def _resolve_weights_filename(models_dir: str, size: str, step: str | None = None) -> tuple[str, str]:
    """Return (checkpoint_dir, weights_filename) inside MODELS/wm-<size>/."""
    wm_dir = os.path.join(models_dir, f"wm-{size}")
    if not os.path.isdir(wm_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {wm_dir}")
    if step:
        cand = f"cooldown_{size}_{step}.pth.tar"
        if os.path.exists(os.path.join(wm_dir, cand)):
            return wm_dir, cand
        raise FileNotFoundError(f"Requested step checkpoint not found: {os.path.join(wm_dir, cand)}")
    if os.path.exists(os.path.join(wm_dir, "world_model.pth.tar")):
        return wm_dir, "world_model.pth.tar"
    cands = sorted(glob.glob(os.path.join(wm_dir, f"cooldown_{size}_*.pth.tar")))
    if not cands:
        cands = [
            p for p in sorted(glob.glob(os.path.join(wm_dir, "*.pth.tar")))
            if os.path.basename(p) != "encoder.pth.tar"
        ]
    if not cands:
        raise FileNotFoundError(f"No predictor weights .pth.tar found in {wm_dir}")
    return wm_dir, os.path.basename(cands[-1])


def create_inprocess_env(
    task: str,
    scene: int = 0,
    paper: bool = True,
    object_name: str = "banana",
):
    """Build an in-process resettable BlockingRoboCasaEnv matching scripts/run_task.sh."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    # Side-effect registrations for ObjectReachKitchen / ObjectPushKitchen
    import robots.robocasa.object_push_kitchen  # noqa: F401
    import robots.robocasa.object_reach_kitchen  # noqa: F401
    from robots.robocasa.blocking_robot_env import (
        ObjectPushBlockingRoboCasaEnv,
        ObjectReachBlockingRoboCasaEnv,
        ObstacleReachBlockingRoboCasaEnv,
        ReachBlockingRoboCasaEnv,
    )
    from robots.robocasa.robot_env import RoboCasaEnv

    cam_names = ["robot0_agentview_left", "robot0_eye_in_hand"]
    common = dict(
        camera_names=cam_names,
        camera_width=320,
        camera_height=240,
        robot="PandaOmron",
        chunk_size=4,
        wm_embodiment="franka_omron_state_delta",
    )

    if task == "obstacle":
        if paper:
            r_min, r_max = 0.25, 0.50
            obs_classes = ("StandMixer", "Blender", "CoffeeMachine", "Toaster")
            obs_clear, obs_jit = 0.05, 0.05
        else:
            r_min, r_max = 0.40, 0.80
            obs_classes = ("CoffeeMachine",)
            obs_clear, obs_jit = None, None
        inner = RoboCasaEnv(
            task_name="CloseStandMixerHead",
            seed=scene,
            reach_task=True,
            reach_task_seed=scene,
            reach_min_distance=r_min,
            reach_max_distance=r_max,
            reach_clear_radius=1.0,
            kitchen_split="target",
            **common,
        )
        kw = dict(
            reach_task_seed=scene,
            reach_min_distance=r_min,
            reach_max_distance=r_max,
            reach_clear_radius=1.0,
            kitchen_split="target",
            obstacle_classes=obs_classes,
            pos_tol=0.001,
            max_steps=200,
        )
        if obs_clear is not None:
            kw["obstacle_clearance_m"] = obs_clear
        if obs_jit is not None:
            kw["obstacle_lateral_jitter_std"] = obs_jit
        return ObstacleReachBlockingRoboCasaEnv(inner, **kw)

    if task == "push":
        k_id = scene % 10
        k_id = 10 if k_id == 0 else k_id
        inner = RoboCasaEnv(
            task_name="ObjectPushKitchen",
            seed=0,
            layout_and_style_ids=[(k_id, k_id)],
            **common,
        )
        return ObjectPushBlockingRoboCasaEnv(
            inner,
            object_push_object_name="flourbag001",
            object_push_task_seed=0,
            object_push_forward_cone_deg=60.0,
            object_push_clear_radius=1.0,
            pos_tol=0.001,
            max_steps=200,
        )

    if task == "objreach":
        if paper:
            ks = (1, 2, 3, 4, 5, 6, 8, 9, 10)
            k_id = ks[scene % len(ks)]
            os_seed = 0
            layout = [(k_id, k_id)]
            min_d, max_pair = 0.11, 0.26
        else:
            os_seed = scene
            layout = None
            min_d, max_pair = 0.0, None
        inner = RoboCasaEnv(
            task_name="ObjectReachKitchen",
            seed=os_seed,
            layout_and_style_ids=layout,
            **common,
        )
        return ObjectReachBlockingRoboCasaEnv(
            inner,
            object_reach_object_name=object_name,
            object_reach_task_seed=os_seed,
            object_reach_max_distance=0.15,
            object_reach_min_distance=min_d,
            object_reach_max_pair_distance=max_pair,
            object_reach_clear_radius=1.0,
            object_reach_max_retries=3,
            pos_tol=0.001,
            max_steps=200,
        )

    # Default: plain reach
    r_min, r_max = (0.25, 0.35) if paper else (0.0, 0.30)
    k_split = "target" if paper else "pretrain"
    inner = RoboCasaEnv(
        task_name="CloseStandMixerHead",
        seed=scene,
        reach_task=True,
        reach_task_seed=scene,
        reach_min_distance=r_min,
        reach_max_distance=r_max,
        reach_clear_radius=1.0,
        kitchen_split=k_split,
        **common,
    )
    return ReachBlockingRoboCasaEnv(
        inner,
        reach_task_seed=scene,
        reach_min_distance=r_min,
        reach_max_distance=r_max,
        reach_clear_radius=1.0,
        kitchen_split=k_split,
        pos_tol=0.001,
        max_steps=200,
    )


def _reset_kwargs(task: str, mode: str, seed: int, scene: int, paper: bool, object_name: str = "banana") -> dict[str, Any]:
    if task == "push":
        return {"mode": mode, "object_push_task_seed": seed}
    if task == "objreach":
        os_seed = 0 if paper else scene
        return {
            "mode": mode,
            "seed": os_seed,
            "object_reach_task_seed": seed,
            "object_reach_object_name": object_name,
        }
    return {"mode": mode, "seed": scene, "reach_task_seed": seed, "reach_episode_idx": 0}


def _extract_images(obs: dict[str, Any], use_cameras: tuple[int, ...] = (0, 1)) -> dict[str, np.ndarray]:
    cams = [str(c) for c in use_cameras]
    keys = [k for k in obs.keys() if k.startswith("img_") and any(c in k for c in cams)]
    return {k: obs[k].copy() for k in keys}


def _encode_images_dict(
    wm,
    img_dict: dict[str, np.ndarray],
    device: str,
    image_size: tuple[int, int] = (240, 320),
):
    import torch
    from PIL import Image

    pil_size = (image_size[1], image_size[0])
    feats = []
    with torch.no_grad():
        for k in img_dict:
            img = np.array(Image.fromarray(img_dict[k]).resize(pil_size))
            feat = wm.encode(img[None], dtype=torch.float16, device=device, size=image_size)[:, None, None]
            feats.append(feat)
    return torch.cat(feats, dim=2).to(torch.float32)  # [1, 1, V, H_p, W_p, D]


def _build_wm_state(wm, obs_features, obs_meta: dict[str, Any], embodiment_id: int, device: str):
    import torch
    from app.robo_jepa.world_model import WorldModelState

    emb_list = getattr(wm.transition_model, "embodiment_list", None)
    emb_name = emb_list[embodiment_id] if (emb_list and 0 <= embodiment_id < len(emb_list)) else None
    proprio_key = "proprio_robocasa" if emb_name == "franka_omron_state_delta" else "pose"
    pose_vec = torch.from_numpy(np.asarray(obs_meta[proprio_key], dtype=np.float32)).to(device)
    wm_poses = pose_vec[None, None] if wm.transition_model.state_tokens > 0 else None
    n_views = int(obs_features.shape[2])
    cam_ids = [0, 2][:n_views] if n_views <= 2 else list(range(n_views))
    wm_cams = torch.tensor([cam_ids], device=device) if wm.transition_model.view_map is not None else None
    wm_emb = torch.tensor([[embodiment_id]], device=device) if wm.transition_model.is_multiembodiment else None
    return WorldModelState.from_features(
        features=obs_features.to(device),
        states=wm_poses,
        view_map=wm_cams,
        embodiment_ids=wm_emb,
    ).to(device)


def _view_l1_costs(pred_f, goal_f) -> dict[str, float]:
    """pred_f: [1, V, D] or [V, D]; goal_f: [1, V, D] -> dict(native, view0, view1)."""
    if pred_f.ndim == 2:
        pred_f = pred_f[None]
    per_v = (pred_f.float().to(goal_f.device) - goal_f.float()).abs().mean(-1)[0]  # [V]
    v0 = float(per_v[0].item())
    v1 = float(per_v[1].item()) if per_v.shape[0] > 1 else v0
    return {"native": 0.5 * (v0 + v1), "view0": v0, "view1": v1}


# ── Simulator Snapshot Collection (Executed Once Across All Model Sizes) ────────────────────────────────


def collect_sim_snapshots(
    task: str,
    seeds: list[int],
    scene: int,
    paper: bool,
    run_sim_fd: bool = True,
    sim_fd_scales: tuple[float, ...] = (0.02, 0.05),
    run_probe_c: bool = True,
) -> dict[str, Any]:
    """Run all RoboCasa resets & scripted sim executions once and cache RGB frames + poses.

    Caching simulator snapshots guarantees bit-identical observations across 22M / 100M / 300M
    and cuts MuJoCo/EGL wall-clock time by ~3x.
    """
    from action_components import split_7d_action

    def _step_delta(env, xyz_base: np.ndarray):
        a7 = np.array([xyz_base[0], xyz_base[1], xyz_base[2], 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return env.step(split_7d_action(a7))

    snapshots: dict[str, Any] = {"task": task, "scene": scene, "paper": paper, "seeds": {}, "obstacle_routes": {}}

    env = create_inprocess_env(task, scene=scene, paper=paper)
    try:
        # Ensure we have at least one foreign goal even if only 1 seed was passed
        aux_foreign_seed = seeds[0] + 101 if len(seeds) == 1 else None
        for s in seeds:
            print(f"[probe] Collecting simulator snapshot for task={task} seed={s} ...")
            try:
                goal_obs, _ = env.reset(**_reset_kwargs(task, "goal", s, scene, paper))
                init_obs, _ = env.reset(**_reset_kwargs(task, "init", s, scene, paper))
            except RuntimeError as exc:
                print(f"[probe] Skipping seed={s} (reset failed: {exc})", file=sys.stderr)
                continue

            start_base = np.asarray(init_obs["proprio_robocasa"][7:10], dtype=np.float64)
            goal_base = np.asarray(goal_obs["proprio_robocasa"][7:10], dtype=np.float64)
            delta_base = goal_base - start_base
            d0_m = float(np.linalg.norm(delta_base))
            # Physical distance gradient w.r.t. base-frame action u at u=0:
            # grad_u ||(start + u) - goal|| = (start - goal) / ||start - goal||
            g_phys = (-delta_base / max(d0_m, 1e-12)).astype(np.float64)

            sim_fd_frames: dict[str, dict[str, Any]] = {}
            if run_sim_fd:
                for sc in sim_fd_scales:
                    axes_data: dict[str, Any] = {}
                    for ax_idx, ax_name in enumerate(("x", "y", "z")):
                        pair = {}
                        for sign_lbl, sign in (("pos", +1.0), ("neg", -1.0)):
                            env.reset(**_reset_kwargs(task, "init", s, scene, paper))
                            vec = np.zeros(3, dtype=np.float32)
                            vec[ax_idx] = sign * sc
                            obs_p, _, _, info_p = _step_delta(env, vec)
                            pair[sign_lbl] = {
                                "images": _extract_images(obs_p),
                                "ee_base": np.asarray(obs_p["proprio_robocasa"][7:10], dtype=np.float64).tolist(),
                                "dist_m": float(
                                    info_p.get(
                                        "reach_distance_to_goal",
                                        info_p.get("object_reach_distance_to_goal", info_p.get("object_push_distance_to_goal", float("nan"))),
                                    )
                                ),
                            }
                        axes_data[ax_name] = pair
                    sim_fd_frames[f"{sc:.4f}"] = axes_data

            entry: dict[str, Any] = {
                "seed": s,
                "goal_images": _extract_images(goal_obs),
                "init_images": _extract_images(init_obs),
                "init_pose": np.asarray(init_obs["pose"], dtype=np.float32),
                "init_proprio_robocasa": np.asarray(init_obs["proprio_robocasa"], dtype=np.float32),
                "goal_pose": np.asarray(goal_obs["pose"], dtype=np.float32),
                "goal_proprio_robocasa": np.asarray(goal_obs["proprio_robocasa"], dtype=np.float32),
                "start_base": start_base.tolist(),
                "goal_base": goal_base.tolist(),
                "d0_m": d0_m,
                "g_phys": g_phys.tolist(),
                "sim_fd_frames": sim_fd_frames,
            }
            if "obstacle_class" in init_obs:
                entry["obstacle_meta"] = {
                    "class": str(init_obs.get("obstacle_class", "")),
                    "name": str(init_obs.get("obstacle_fixture_name", "")),
                    "y_half_extent_m": float(init_obs.get("obstacle_y_half_extent_m", 0.12)),
                    "world_top_z": float(init_obs.get("obstacle_world_top_z", 0.0)),
                    "start_world_z": float(init_obs["pose"][2]),
                }
            snapshots["seeds"][s] = entry

        if aux_foreign_seed is not None:
            fg_obs, _ = env.reset(**_reset_kwargs(task, "goal", aux_foreign_seed, scene, paper))
            snapshots["aux_foreign_goal_images"] = _extract_images(fg_obs)

        # If task is already obstacle, collect Probe C routes on this same env!
        if run_probe_c and task == "obstacle":
            snapshots["obstacle_routes"] = _collect_obstacle_routes_on_env(env, seeds, scene, paper, _step_delta)
    finally:
        try:
            env.close()
        except Exception:
            pass

    # If task != obstacle and Probe C requested, spin up an ObstacleReach env cleanly
    if run_probe_c and task != "obstacle":
        obs_env = create_inprocess_env("obstacle", scene=scene, paper=paper)
        try:
            snapshots["obstacle_routes"] = _collect_obstacle_routes_on_env(obs_env, seeds, scene, paper, _step_delta)
        finally:
            try:
                obs_env.close()
            except Exception:
                pass

    return snapshots


def _collect_obstacle_routes_on_env(env, seeds: list[int], scene: int, paper: bool, step_fn) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for s in seeds:
        print(f"[probe] Collecting ObstacleReach H=5 scripted routes for seed={s} ...")
        try:
            goal_obs, _ = env.reset(**_reset_kwargs("obstacle", "goal", s, scene, paper))
            init_obs, _ = env.reset(**_reset_kwargs("obstacle", "init", s, scene, paper))
        except RuntimeError as exc:
            print(f"[probe] Skipping ObstacleReach seed={s} (reset failed: {exc})", file=sys.stderr)
            continue
        start_base = np.asarray(init_obs["proprio_robocasa"][7:10], dtype=np.float64)
        goal_base = np.asarray(goal_obs["proprio_robocasa"][7:10], dtype=np.float64)
        d0_m = float(np.linalg.norm(goal_base - start_base))

        # Calibrate obstacle clearance from obstacle_meta when available
        obs_top_z = float(init_obs.get("obstacle_world_top_z", init_obs["pose"][2] + 0.14))
        clear_z = max(0.20, (obs_top_z - float(init_obs["pose"][2])) + 0.08)
        clear_z = min(clear_z, 0.32)
        clear_xy = max(0.18, float(init_obs.get("obstacle_y_half_extent_m", 0.12)) + 0.08)

        routes = build_scripted_routes(
            start_base, goal_base,
            obstacle_clear_xy_m=clear_xy,
            obstacle_clear_z_m=clear_z,
            horizon=5,
            maxnorm=0.30,
        )
        route_runs: dict[str, Any] = {}
        for r_name in ROUTE_ORDER:
            acts = routes[r_name]
            env.reset(**_reset_kwargs("obstacle", "init", s, scene, paper))
            obs_cur = init_obs
            info_cur: dict[str, Any] = {}
            ee_path = [start_base.tolist()]
            step_dists_cm = [d0_m * 100.0]
            for h in range(len(acts)):
                obs_cur, _, _, info_cur = step_fn(env, acts[h])
                ee_path.append(np.asarray(obs_cur["proprio_robocasa"][7:10], dtype=np.float64).tolist())
                d_step = float(info_cur.get("reach_distance_to_goal", np.linalg.norm(obs_cur["proprio_robocasa"][7:10] - goal_base)))
                step_dists_cm.append(d_step * 100.0)
            d_final_cm = step_dists_cm[-1]
            r_final = float(info_cur.get("reach_reward", max(0.0, 1.0 - (d_final_cm / 100.0) / max(d0_m, 1e-6))))
            route_runs[r_name] = {
                "actions": acts.tolist(),
                "final_images": _extract_images(obs_cur),
                "d_T_phys_cm": d_final_cm,
                "r_T_phys": r_final,
                "step_dists_cm": step_dists_cm,
                "ee_path_base": ee_path,
                "final_residual_m": float(info_cur.get("blocking_residual_m", float("nan"))),
            }

        out[s] = {
            "seed": s,
            "obstacle_class": str(init_obs.get("obstacle_class", "unknown")),
            "d0_cm": d0_m * 100.0,
            "goal_images": _extract_images(goal_obs),
            "init_images": _extract_images(init_obs),
            "init_pose": np.asarray(init_obs["pose"], dtype=np.float32),
            "init_proprio_robocasa": np.asarray(init_obs["proprio_robocasa"], dtype=np.float32),
            "routes": route_runs,
        }
    return out


# ── Probe A: Autodiff Parity & Scale Alignment ──────────────────────────────────────────────────────────


def run_probe_a(
    wm,
    planners_mod,
    seed_snap: dict[str, Any],
    obs_features,
    goal_features,
    device: str,
    scales: tuple[float, ...] = PROBE_A_SCALES,
    tiny_eps: float = 1e-3,
) -> dict[str, Any]:
    """Evaluate cached/uncached parity, autodiff vs tiny-FD, multi-scale FD, and sim-encoded FD."""
    import torch

    scorer = planners_mod.core.Scorer(goal_features, [0.5, 0.5], device)
    obs_meta = {
        "pose": seed_snap["init_pose"],
        "proprio_robocasa": seed_snap["init_proprio_robocasa"],
    }
    g_phys = np.asarray(seed_snap["g_phys"], dtype=np.float64)
    # Encode simulator FD frames once for this model size
    sim_fd_grads: dict[str, dict[str, list[float]]] = {}
    for sc_key, axes_dict in (seed_snap.get("sim_fd_frames") or {}).items():
        sc_val = float(sc_key)
        per_view_g = {v: [0.0, 0.0, 0.0] for v in ("native", "view0", "view1")}
        for ax_idx, ax_name in enumerate(("x", "y", "z")):
            f_pos = _encode_images_dict(wm, axes_dict[ax_name]["pos"]["images"], device).flatten(3, 5)[:, 0]
            f_neg = _encode_images_dict(wm, axes_dict[ax_name]["neg"]["images"], device).flatten(3, 5)[:, 0]
            c_pos = _view_l1_costs(f_pos, scorer.goal)
            c_neg = _view_l1_costs(f_neg, scorer.goal)
            for v in ("native", "view0", "view1"):
                per_view_g[v][ax_idx] = (c_pos[v] - c_neg[v]) / (2.0 * sc_val)
        sim_fd_grads[sc_key] = per_view_g

    emb_list = getattr(wm.transition_model, "embodiment_list", None) or []
    configs = [(1, 2, "H1_emb2"), (5, 3, "H5_emb3")]
    results: dict[str, Any] = {"g_phys": g_phys.tolist(), "sim_fd_grads": sim_fd_grads, "horizons": {}}

    for H, emb_id, cfg_name in configs:
        if emb_list and emb_id >= len(emb_list):
            continue
        wm_state = _build_wm_state(wm, obs_features, obs_meta, emb_id, device)
        prob_cached = planners_mod.core.Problem(wm_state, goal_features, [0.5, 0.5], wm.step, device, True,
            maxnorm=0.30 if emb_id == 3 else 0.05, repeat=1)
        prob_uncached = planners_mod.core.Problem(wm_state, goal_features, [0.5, 0.5], wm.step, device, False,
            maxnorm=0.30 if emb_id == 3 else 0.05, repeat=1)

        # Small interior non-zero action point (inside emb=2's 0.05m OSC saturation bound!)
        rng = np.random.default_rng(1000 + seed_snap["seed"] * 17 + H)
        base_dir = rng.normal(size=(1, H, 3)).astype(np.float32)
        base_dir /= np.maximum(np.linalg.norm(base_dir, axis=-1, keepdims=True), 1e-6)
        x_eval_np = (0.015 * base_dir).astype(np.float32)
        x_eval = torch.from_numpy(x_eval_np).to(device)

        # (A1) Cached vs Uncached forward parity (fp32)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            f_cached = prob_cached.features(x_eval, count=False).to(device)
            f_uncached = prob_uncached.features(x_eval, count=False).to(device)
            j_cached = float(scorer.J(f_cached).item())
            j_uncached = float(scorer.J(f_uncached).item())
            feat_diff = (f_cached - f_uncached).abs()
            parity = {
                "max_abs_feat_diff": float(feat_diff.max().item()),
                "mean_abs_feat_diff": float(feat_diff.mean().item()),
                "J_cached": j_cached,
                "J_uncached": j_uncached,
                "abs_J_diff": abs(j_cached - j_uncached),
            }

        # (A2) Autodiff gradients (fp32 L1, fp32 L2, fp16 L1)
        def _ad_grad(use_fp32: bool, loss_mode: str = "l1", loss_scale: float = 1.0) -> tuple[np.ndarray, bool]:
            x_var = x_eval.clone().detach().requires_grad_(True)
            with planners_mod.shooting.differentiable(use_fp32):
                if not use_fp32:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                        f_out = prob_cached.features(x_var, count=False)
                        loss = scorer.J(f_out) if loss_mode == "l1" else scorer.J2(f_out)
                        (g,) = torch.autograd.grad(loss.sum() * loss_scale, x_var)
                else:
                    f_out = prob_cached.features(x_var, count=False)
                    loss = scorer.J(f_out) if loss_mode == "l1" else scorer.J2(f_out)
                    (g,) = torch.autograd.grad(loss.sum() * loss_scale, x_var)
            g = (g / loss_scale).detach().float().cpu().numpy()[0]  # [H, 3]
            finite = bool(np.isfinite(g).all())
            return np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0), finite

        g_ad_l1, fin_l1 = _ad_grad(use_fp32=True, loss_mode="l1", loss_scale=1.0)
        g_ad_l2, _ = _ad_grad(use_fp32=True, loss_mode="l2", loss_scale=1.0)
        g_ad_fp16, fin_fp16 = _ad_grad(use_fp32=False, loss_mode="l1", loss_scale=4096.0)

        # Tiny central finite difference over ALL 3H coordinates (code-correctness check)
        n_coords = H * 3
        pert = x_eval.repeat(2 * n_coords, 1, 1)
        for idx in range(n_coords):
            h_i, d_i = divmod(idx, 3)
            pert[2 * idx, h_i, d_i] += tiny_eps
            pert[2 * idx + 1, h_i, d_i] -= tiny_eps
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            f_pert = prob_cached.features(pert, count=False)
            j_pert = scorer.J(f_pert).cpu().numpy()
        g_fd_tiny = ((j_pert[0::2] - j_pert[1::2]) / (2.0 * tiny_eps)).reshape(H, 3)

        tiny_check = {
            "eps_m": tiny_eps,
            "cos_ad_vs_tiny_fd": cosine_sim(g_ad_l1, g_fd_tiny),
            "rel_l2_err": rel_l2_err(g_ad_l1, g_fd_tiny),
            "mag_ratio_ad_over_fd": mag_ratio(g_ad_l1, g_fd_tiny),
            "grad_norm_ad_l1": float(np.linalg.norm(g_ad_l1)),
            "grad_norm_fd_tiny": float(np.linalg.norm(g_fd_tiny)),
            "cos_ad_fp16_vs_fp32": cosine_sim(g_ad_fp16, g_ad_l1),
            "cos_ad_l2_vs_l1": cosine_sim(g_ad_l2, g_ad_l1),
            "finite_fp32": fin_l1,
            "finite_fp16": fin_fp16,
        }

        # (A3) Multi-scale finite differences on step-0 translation around u=0 (directly aligned with sim FD & g_phys!)
        x_zero = torch.zeros((1, H, 3), device=device, dtype=torch.float32)
        x_zero_var = x_zero.clone().requires_grad_(True)
        with planners_mod.shooting.differentiable(True):
            f_z = prob_cached.features(x_zero_var, count=False)
            (g_z,) = torch.autograd.grad(scorer.J(f_z).sum(), x_zero_var)
        g_ad_u0_step0 = np.nan_to_num(g_z.detach().float().cpu().numpy()[0, 0])

        scale_rows = []
        for s_m in scales:
            # 6 perturbations (+/- s_m along x, y, z) on step 0 in one batch
            batch_x = x_zero.repeat(6, 1, 1)
            for ax_i in range(3):
                batch_x[2 * ax_i, 0, ax_i] += s_m
                batch_x[2 * ax_i + 1, 0, ax_i] -= s_m
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                f_s = prob_cached.features(batch_x, count=False)
                j_s = scorer.J(f_s).cpu().numpy()
                per_v = (f_s - scorer.goal).abs().mean(-1).cpu().numpy()  # [6, V]
            g_wm_fd = (j_s[0::2] - j_s[1::2]) / (2.0 * s_m)
            g_wm_v0 = (per_v[0::2, 0] - per_v[1::2, 0]) / (2.0 * s_m)
            g_wm_v1 = (per_v[0::2, 1] - per_v[1::2, 1]) / (2.0 * s_m) if per_v.shape[1] > 1 else g_wm_v0

            row: dict[str, Any] = {
                "scale_m": s_m,
                "cos_ad_vs_wm_fd": cosine_sim(g_ad_u0_step0, g_wm_fd),
                "mag_ratio_ad_over_wm_fd": mag_ratio(g_ad_u0_step0, g_wm_fd),
                "cos_wm_fd_vs_phys": cosine_sim(g_wm_fd, g_phys),
                "cos_wm_v0_vs_phys": cosine_sim(g_wm_v0, g_phys),
                "cos_wm_v1_vs_phys": cosine_sim(g_wm_v1, g_phys),
                "wm_fd_norm": float(np.linalg.norm(g_wm_fd)),
            }
            sc_key = f"{s_m:.4f}"
            if sc_key in sim_fd_grads:
                g_sim_nat = np.asarray(sim_fd_grads[sc_key]["native"], dtype=np.float64)
                g_sim_v0 = np.asarray(sim_fd_grads[sc_key]["view0"], dtype=np.float64)
                g_sim_v1 = np.asarray(sim_fd_grads[sc_key]["view1"], dtype=np.float64)
                row.update({
                    "cos_ad_vs_sim_fd": cosine_sim(g_ad_u0_step0, g_sim_nat),
                    "cos_wm_fd_vs_sim_fd": cosine_sim(g_wm_fd, g_sim_nat),
                    "mag_ratio_wm_over_sim_fd": mag_ratio(g_wm_fd, g_sim_nat),
                    "cos_sim_fd_vs_phys": cosine_sim(g_sim_nat, g_phys),
                    "cos_sim_v0_vs_phys": cosine_sim(g_sim_v0, g_phys),
                    "cos_sim_v1_vs_phys": cosine_sim(g_sim_v1, g_phys),
                })
            scale_rows.append(row)

        results["horizons"][cfg_name] = {
            "horizon": H,
            "embodiment_id": emb_id,
            "cached_vs_uncached": parity,
            "autodiff_vs_tiny_fd": tiny_check,
            "cos_ad_u0_vs_phys": cosine_sim(g_ad_u0_step0, g_phys),
            "g_ad_u0_step0": g_ad_u0_step0.tolist(),
            "scale_alignment": scale_rows,
        }
    return results


# ── Probe B: Goal-Free Contraction & View Asymmetry ─────────────────────────────────────────────────────


def run_probe_b(
    wm,
    planners_mod,
    seed_snap: dict[str, Any],
    obs_features,
    real_goal_features,
    foreign_goal_features,
    device: str,
    radii: tuple[float, ...] = PROBE_B_RADII,
    n_dirs: int = 12,
) -> dict[str, Any]:
    """Evaluate predicted L1 change vs real & foreign goals across views, radii, and horizons h=1..5."""
    import torch

    obs_meta = {
        "pose": seed_snap["init_pose"],
        "proprio_robocasa": seed_snap["init_proprio_robocasa"],
    }
    emb_list = getattr(wm.transition_model, "embodiment_list", None) or []
    emb_id = 3 if (not emb_list or 3 < len(emb_list)) else 0
    H = 5
    wm_state = _build_wm_state(wm, obs_features, obs_meta, emb_id, device)
    prob = planners_mod.core.Problem(wm_state, real_goal_features, [0.5, 0.5], wm.step, device, True,
        maxnorm=0.30 if emb_id == 3 else 0.05, repeat=1)

    goal_real = real_goal_features.flatten(3, 5)[:, 0].float().to(device)     # [1, V, D]
    goal_for = foreign_goal_features.flatten(3, 5)[:, 0].float().to(device)  # [1, V, D]
    D = goal_real.shape[-1]

    # Unit directions: M random-like Fibonacci sphere directions + direct toward-goal unit direction
    dirs = fibonacci_sphere_directions(n_dirs)  # [M, 3]
    delta_base = np.asarray(seed_snap["goal_base"], dtype=np.float64) - np.asarray(seed_snap["start_base"], dtype=np.float64)
    toward_dir = (delta_base / max(float(np.linalg.norm(delta_base)), 1e-12)).astype(np.float32)

    # Evaluate zero baseline (H=5, every=True) once
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        f_zero_all = prob.features(torch.zeros((1, H, 3), device=device), count=False, every=True)  # [1, V, H*D]

    def _per_step_view_l1(f_all, goal_flat):
        """f_all: [N, V, H*D] -> dict view -> np.ndarray [N, H]."""
        N, V, _ = f_all.shape
        f_h = f_all.view(N, V, H, D)
        l1_v = (f_h - goal_flat[:, :, None, :]).abs().mean(-1).cpu().numpy()  # [N, V, H]
        v0 = l1_v[:, 0, :]
        v1 = l1_v[:, 1, :] if V > 1 else v0
        return {"native": 0.5 * (v0 + v1), "view0": v0, "view1": v1}

    zero_real = _per_step_view_l1(f_zero_all, goal_real)
    zero_for = _per_step_view_l1(f_zero_all, goal_for)

    radius_records = []
    for r_m in radii:
        # Repeat constant per-step vector of magnitude r_m across H steps for M dirs + toward_goal
        all_dirs = np.vstack([dirs, toward_dir[None, :]])  # [M+1, 3]
        acts_np = np.repeat((r_m * all_dirs)[:, None, :], H, axis=1).astype(np.float32)
        acts_t = torch.from_numpy(acts_np).to(device)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            f_all = prob.features(acts_t, count=False, every=True)

        c_real = _per_step_view_l1(f_all, goal_real)
        c_for = _per_step_view_l1(f_all, goal_for)

        per_view_out: dict[str, Any] = {}
        for v in ("native", "view0", "view1"):
            dj_real = c_real[v][:n_dirs] - zero_real[v][0:1]    # [M, H]
            dj_for = c_for[v][:n_dirs] - zero_for[v][0:1]       # [M, H]
            dj_goal_real = (c_real[v][n_dirs] - zero_real[v][0]).tolist()
            dj_goal_for = (c_for[v][n_dirs] - zero_for[v][0]).tolist()
            per_view_out[v] = {
                "mean_dJ_real": dj_real.mean(axis=0).tolist(),
                "std_dJ_real": dj_real.std(axis=0).tolist(),
                "frac_decrease_real": (dj_real < 0.0).mean(axis=0).tolist(),
                "mean_dJ_foreign": dj_for.mean(axis=0).tolist(),
                "std_dJ_foreign": dj_for.std(axis=0).tolist(),
                "frac_decrease_foreign": (dj_for < 0.0).mean(axis=0).tolist(),
                "dJ_toward_goal_real": dj_goal_real,
                "dJ_toward_goal_foreign": dj_goal_for,
                "goal_specificity": (dj_for.mean(axis=0) - np.asarray(dj_goal_real)).tolist(),
            }

        # View asymmetry: |delta J view0| / |delta J view1| per horizon
        v0_abs = np.abs(np.asarray(per_view_out["view0"]["mean_dJ_real"]))
        v1_abs = np.abs(np.asarray(per_view_out["view1"]["mean_dJ_real"]))
        asym = (v0_abs / np.maximum(v1_abs, 1e-8)).tolist()

        radius_records.append({
            "radius_m": r_m,
            "radius_cm": r_m * 100.0,
            "views": per_view_out,
            "view0_over_view1_abs_ratio": asym,
        })

    return {
        "embodiment_id": emb_id,
        "horizons": list(PROBE_B_HORIZONS),
        "n_directions": n_dirs,
        "zero_baseline": {
            "real": {v: zero_real[v][0].tolist() for v in ("native", "view0", "view1")},
            "foreign": {v: zero_for[v][0].tolist() for v in ("native", "view0", "view1")},
        },
        "radii": radius_records,
    }


# ── Probe C: ObstacleReach H=5 Route Separability ───────────────────────────────────────────────────────


def run_probe_c(
    wm,
    planners_mod,
    route_snap: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    """Compare physical distance, realized encoded L1, and predicted J_term on ObstacleReach routes."""
    import torch

    obs_features = _encode_images_dict(wm, route_snap["init_images"], device)
    goal_features = _encode_images_dict(wm, route_snap["goal_images"], device)
    scorer = planners_mod.core.Scorer(goal_features, [0.5, 0.5], device)
    obs_meta = {
        "pose": route_snap["init_pose"],
        "proprio_robocasa": route_snap["init_proprio_robocasa"],
    }
    emb_list = getattr(wm.transition_model, "embodiment_list", None) or []
    emb_id = 3 if (not emb_list or 3 < len(emb_list)) else 0
    wm_state = _build_wm_state(wm, obs_features, obs_meta, emb_id, device)
    prob = planners_mod.core.Problem(wm_state, goal_features, [0.5, 0.5], wm.step, device, True,
        maxnorm=0.30 if emb_id == 3 else 0.05, repeat=1)
    D = scorer.goal.shape[-1]

    routes_out: dict[str, Any] = {}
    for r_name in ROUTE_ORDER:
        r_data = route_snap["routes"][r_name]
        # Realized encoded L1 cost from simulator's final camera frames
        f_real = _encode_images_dict(wm, r_data["final_images"], device).flatten(3, 5)[:, 0]
        j_realized = _view_l1_costs(f_real, scorer.goal)

        # World-model predicted 5-step rollout
        acts_t = torch.tensor(r_data["actions"], dtype=torch.float32, device=device)[None]  # [1, 5, 3]
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            f_all = prob.features(acts_t, count=False, every=True)  # [1, V, 5*D]
        H = acts_t.shape[1]
        j_steps = [
            float(scorer.J(f_all[..., h * D : (h + 1) * D]).item())
            for h in range(H)
        ]
        j_term = _view_l1_costs(f_all[..., (H - 1) * D : H * D], scorer.goal)

        routes_out[r_name] = {
            "d_T_phys_cm": r_data["d_T_phys_cm"],
            "r_T_phys": r_data["r_T_phys"],
            "J_realized": j_realized,
            "J_term_pred": j_term,
            "J_steps_pred": j_steps,
        }

    # Route separability summary
    detour_names = ("arc_left", "arc_right", "arc_up")
    phys_vec = [routes_out[r]["d_T_phys_cm"] for r in ROUTE_ORDER]
    best_phys_route = min(ROUTE_ORDER, key=lambda r: routes_out[r]["d_T_phys_cm"])

    view_summary: dict[str, Any] = {}
    for v in ("native", "view0", "view1"):
        pred_vec = [routes_out[r]["J_term_pred"][v] for r in ROUTE_ORDER]
        real_vec = [routes_out[r]["J_realized"][v] for r in ROUTE_ORDER]
        best_pred = min(ROUTE_ORDER, key=lambda r: routes_out[r]["J_term_pred"][v])
        best_detour_pred = min(routes_out[r]["J_term_pred"][v] for r in detour_names)
        straight_pred = routes_out["straight"]["J_term_pred"][v]
        view_summary[v] = {
            "best_wm_route": best_pred,
            "wm_prefers_detour_over_straight": bool(best_detour_pred < straight_pred),
            "detour_margin_vs_straight": float(straight_pred - best_detour_pred),
            "spearman_pred_vs_phys": spearman_rank_corr(pred_vec, phys_vec),
            "spearman_pred_vs_realized": spearman_rank_corr(pred_vec, real_vec),
        }

    return {
        "seed": route_snap["seed"],
        "obstacle_class": route_snap["obstacle_class"],
        "d0_cm": route_snap["d0_cm"],
        "best_phys_route": best_phys_route,
        "routes": routes_out,
        "summary": view_summary,
    }


# ── Publication Multi-Panel Probe Cards (Offline-Capable) ───────────────────────────────────────────────


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(AX_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(colors=INK_MUTED, labelsize=9.5)
    ax.grid(True, linestyle="--", linewidth=0.65, color=GRID_COLOR, alpha=0.9)
    ax.set_axisbelow(True)


def plot_probe_card(size_result: dict[str, Any], out_png: str, out_pdf: str | None = None) -> None:
    """Render a crisp 3-panel diagnostic card (Probes A, B, C) for one predictor size."""
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    })

    size = size_result.get("size", "unknown")
    seeds_a = size_result.get("probe_a", [])
    seeds_b = size_result.get("probe_b", [])
    seeds_c = size_result.get("probe_c", [])

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.2), facecolor=CARD_BG)
    ax_a, ax_b, ax_c = axes
    for ax in axes:
        _style_ax(ax)

    # ── Panel A: Autodiff vs Multi-Scale FD & Sim Alignment ──
    if seeds_a:
        horizon_styles = {
            "H1_emb2": ("H=1 (emb 2)", "#2563EB", "o"),
            "H5_emb3": ("H=5 (emb 3)", "#059669", "s"),
        }
        parity_lines = []
        for h_key, (h_lbl, col, mk) in horizon_styles.items():
            h_entries = [s["horizons"][h_key] for s in seeds_a if h_key in s.get("horizons", {})]
            if not h_entries:
                continue
            scales = [r["scale_m"] * 100.0 for r in h_entries[0]["scale_alignment"]]
            cos_ad_wm = np.nanmean([[r["cos_ad_vs_wm_fd"] for r in e["scale_alignment"]] for e in h_entries], axis=0)
            cos_wm_phys = np.nanmean([[r["cos_wm_fd_vs_phys"] for r in e["scale_alignment"]] for e in h_entries], axis=0)
            ax_a.plot(scales, cos_ad_wm, color=col, lw=2.3, marker=mk, label=f"{h_lbl}: cos(AD, WM-FD)")
            ax_a.plot(scales, cos_wm_phys, color=col, lw=1.7, ls="--", marker=mk, alpha=0.75, label=f"{h_lbl}: cos(WM-FD, Phys)")

            # Overlay simulator-encoded FD alignment points where available
            sim_xs, sim_ys = [], []
            for r_i, sc_cm in enumerate(scales):
                vals = [e["scale_alignment"][r_i].get("cos_wm_fd_vs_sim_fd", float("nan")) for e in h_entries]
                if any(np.isfinite(vals)):
                    sim_xs.append(sc_cm)
                    sim_ys.append(float(np.nanmean(vals)))
            if sim_xs:
                ax_a.scatter(sim_xs, sim_ys, color=col, marker="*", s=160, edgecolor="#FFFFFF", lw=0.8, zorder=5,
                             label=f"{h_lbl}: cos(WM-FD, Sim)")

            tiny_cos = float(np.nanmean([e["autodiff_vs_tiny_fd"]["cos_ad_vs_tiny_fd"] for e in h_entries]))
            cache_diff = float(np.nanmean([e["cached_vs_uncached"]["abs_J_diff"] for e in h_entries]))
            parity_lines.append(f"{h_lbl}: tiny-FD={tiny_cos:.4f}, ΔJ_cache={cache_diff:.1e}")

        ax_a.axhline(0.0, color=INK_MUTED, lw=0.9, ls=":")
        ax_a.set_ylim(-1.05, 1.12)
        ax_a.set_xlabel("Perturbation scale s (cm)")
        ax_a.set_ylabel("Cosine similarity")
        sub_a = "\n" + " | ".join(parity_lines) if parity_lines else ""
        ax_a.set_title("Probe A: Autodiff Parity & Scale Alignment", color=INK_DARK, pad=22)
        if parity_lines:
            ax_a.text(
                0.5, 1.02, "  ·  ".join(parity_lines),
                transform=ax_a.transAxes, va="bottom", ha="center", fontsize=7.5,
                family="DejaVu Sans Mono", color=INK_MUTED,
            )
        ax_a.legend(
            fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.17),
            ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR,
        )
    else:
        ax_a.text(0.5, 0.5, "Probe A not run", transform=ax_a.transAxes, ha="center", va="center", color=INK_MUTED)

    # ── Panel B: Goal-Free Contraction & View Asymmetry (at r=5cm across h=1..5) ──
    if seeds_b:
        horizons = seeds_b[0]["horizons"]
        # Pick radius closest to 5 cm
        radii_list = seeds_b[0]["radii"]
        r_idx = int(np.argmin([abs(r["radius_cm"] - 5.0) for r in radii_list]))
        r_cm = radii_list[r_idx]["radius_cm"]

        for v_key, v_lbl in (("native", "Native 0.5/0.5"), ("view0", "View 0 (Side)"), ("view1", "View 1 (Wrist)")):
            col = VIEW_COLORS[v_key]
            dj_real = np.nanmean([s["radii"][r_idx]["views"][v_key]["mean_dJ_real"] for s in seeds_b], axis=0)
            dj_for = np.nanmean([s["radii"][r_idx]["views"][v_key]["mean_dJ_foreign"] for s in seeds_b], axis=0)
            ax_b.plot(horizons, dj_real, color=col, lw=2.3, marker="o", label=f"{v_lbl} · Real")
            ax_b.plot(horizons, dj_for, color=col, lw=1.7, ls="--", marker="x", alpha=0.8, label=f"{v_lbl} · Foreign")

        ax_b.axhline(0.0, color=INK_DARK, lw=1.0, ls=":")
        ax_b.set_xticks(horizons)
        ax_b.set_xlabel("Rollout horizon h (steps)")
        ax_b.set_ylabel("Mean ΔJ vs zero action (< 0 = contraction)")
        ax_b.set_title(f"Probe B: Goal-Free Contraction & Views (r={r_cm:.0f} cm)", color=INK_DARK, pad=22)
        ax_b.legend(
            fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.17),
            ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR,
        )
    else:
        ax_b.text(0.5, 0.5, "Probe B not run", transform=ax_b.transAxes, ha="center", va="center", color=INK_MUTED)

    # ── Panel C: ObstacleReach H=5 Route Separability ──
    if seeds_c:
        x_pos = np.arange(len(ROUTE_ORDER))
        phys_d = [float(np.nanmean([s["routes"][r]["d_T_phys_cm"] for s in seeds_c])) for r in ROUTE_ORDER]
        pred_nat = [float(np.nanmean([s["routes"][r]["J_term_pred"]["native"] for s in seeds_c])) for r in ROUTE_ORDER]
        real_nat = [float(np.nanmean([s["routes"][r]["J_realized"]["native"] for s in seeds_c])) for r in ROUTE_ORDER]
        pred_v0 = [float(np.nanmean([s["routes"][r]["J_term_pred"]["view0"] for s in seeds_c])) for r in ROUTE_ORDER]
        pred_v1 = [float(np.nanmean([s["routes"][r]["J_term_pred"]["view1"] for s in seeds_c])) for r in ROUTE_ORDER]

        w = 0.26
        ax_c.bar(x_pos - w, real_nat, width=w, color="#94A3B8", alpha=0.85, label="Realized J (sim enc)")
        ax_c.bar(x_pos, pred_nat, width=w, color="#059669", alpha=0.92, label="WM J_term (native)")
        ax_c.plot(x_pos, pred_v0, color="#2563EB", ls="--", marker="^", lw=1.5, label="WM J_term (View 0)")
        ax_c.plot(x_pos, pred_v1, color="#DC5842", ls=":", marker="v", lw=1.5, label="WM J_term (View 1)")

        ax_c2 = ax_c.twinx()
        ax_c2.spines["top"].set_visible(False)
        ax_c2.spines["right"].set_color("#D97706")
        ax_c2.plot(x_pos + w, phys_d, color="#D97706", marker="D", lw=2.0, markersize=6, label="Physical d_T (cm)")
        ax_c2.set_ylabel("Physical final distance d_T (cm)", color="#B45309")
        ax_c2.tick_params(axis="y", colors="#B45309", labelsize=9)

        ax_c.set_xticks(x_pos)
        ax_c.set_xticklabels(ROUTE_ORDER, rotation=15, ha="right", fontsize=9)
        ax_c.set_ylabel("Terminal Latent L1 Cost (lower = better)")
        ax_c.set_title("Probe C: ObstacleReach H=5 Route Separability", color=INK_DARK, pad=22)

        # Verdict pill neatly positioned above plot area (zero overlap with bars/legend!)
        pref_rate = float(np.mean([1.0 if s["summary"]["native"]["wm_prefers_detour_over_straight"] else 0.0 for s in seeds_c]))
        margin = float(np.nanmean([s["summary"]["native"]["detour_margin_vs_straight"] for s in seeds_c]))
        rho = float(np.nanmean([s["summary"]["native"]["spearman_pred_vs_phys"] for s in seeds_c]))
        verdict_txt = f"Detour > Straight: {pref_rate*100:.0f}%  ·  margin={margin:+.4f}  ·  ρ={rho:+.2f}"
        ax_c.text(
            0.5, 1.02, verdict_txt,
            transform=ax_c.transAxes, va="bottom", ha="center", fontsize=8.0,
            family="DejaVu Sans Mono", fontweight="bold",
            color="#047857" if margin > 0 else "#B91C1C",
        )

        # Combine legends cleanly below axis
        h1, l1 = ax_c.get_legend_handles_labels()
        h2, l2 = ax_c2.get_legend_handles_labels()
        ax_c.legend(
            h1 + h2, l1 + l2,
            fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.17),
            ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR,
        )
    else:
        ax_c.text(0.5, 0.5, "Probe C not run", transform=ax_c.transAxes, ha="center", va="center", color=INK_MUTED)

    fig.suptitle(
        f"RoboJEPA Geometry & Differentiability Diagnostic — wm-{size}  (task={size_result.get('task', '?')}, seeds={size_result.get('seeds', [])})",
        fontsize=13.5,
        fontweight="bold",
        color=INK_DARK,
        y=0.98,
    )
    fig.tight_layout(rect=[0.01, 0.03, 0.99, 0.92])
    fig.savefig(out_png, dpi=220, facecolor=CARD_BG, bbox_inches="tight")
    if out_pdf:
        fig.savefig(out_pdf, facecolor=CARD_BG, bbox_inches="tight")
    plt.close(fig)


def plot_cross_size_card(all_results: list[dict[str, Any]], out_png: str, out_pdf: str | None = None) -> None:
    """Render a cross-size comparison card (e.g. 22M -> 100M -> 300M) summarizing Probes A, B, C."""
    if len(all_results) == 1:
        plot_probe_card(all_results[0], out_png, out_pdf=out_pdf)
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold"})

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(16.5, 5.4), facecolor=CARD_BG)
    for ax in (ax_a, ax_b, ax_c):
        _style_ax(ax)

    sizes = [r["size"] for r in all_results]
    x_sz = np.arange(len(sizes))

    # Panel A: Scale-wise Autodiff vs Tiny-FD & WM-FD vs Physical Alignment (H=5)
    tiny_cos_vals, wm_phys_vals, wm_sim_vals = [], [], []
    for r in all_results:
        pa = r.get("probe_a", [])
        h_key = "H5_emb3" if any("H5_emb3" in s.get("horizons", {}) for s in pa) else "H1_emb2"
        ents = [s["horizons"][h_key] for s in pa if h_key in s.get("horizons", {})]
        if ents:
            tiny_cos_vals.append(float(np.nanmean([e["autodiff_vs_tiny_fd"]["cos_ad_vs_tiny_fd"] for e in ents])))
            wm_phys_vals.append(float(np.nanmean([e["scale_alignment"][-1]["cos_wm_fd_vs_phys"] for e in ents])))
            sim_v = [e["scale_alignment"][-1].get("cos_wm_fd_vs_sim_fd", float("nan")) for e in ents]
            wm_sim_vals.append(float(np.nanmean(sim_v)) if any(np.isfinite(sim_v)) else float("nan"))
        else:
            tiny_cos_vals.append(float("nan"))
            wm_phys_vals.append(float("nan"))
            wm_sim_vals.append(float("nan"))

    w = 0.25
    ax_a.bar(x_sz - w, tiny_cos_vals, width=w, color="#2563EB", label="cos(AD, Tiny-FD)")
    ax_a.bar(x_sz, wm_phys_vals, width=w, color="#059669", label="cos(WM-FD@5cm, Phys)")
    if any(np.isfinite(wm_sim_vals)):
        ax_a.bar(x_sz + w, [0 if not np.isfinite(v) else v for v in wm_sim_vals], width=w, color="#D97706", label="cos(WM-FD@5cm, Sim)")
    ax_a.axhline(0.0, color=INK_MUTED, lw=0.9, ls=":")
    ax_a.set_xticks(x_sz)
    ax_a.set_xticklabels([f"wm-{s}" for s in sizes])
    ax_a.set_ylim(-1.05, 1.12)
    ax_a.set_ylabel("Cosine similarity")
    ax_a.set_title("Probe A across Scale: Gradient Alignment", color=INK_DARK)
    ax_a.legend(fontsize=8, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)

    # Panel B: Goal-Free Contraction (mean dJ foreign at h=5, r=5cm) & Goal Specificity across Scale
    for_contr, goal_spec = [], []
    for r in all_results:
        pb = r.get("probe_b", [])
        if pb:
            r_idx = int(np.argmin([abs(rr["radius_cm"] - 5.0) for rr in pb[0]["radii"]]))
            for_contr.append(float(np.nanmean([s["radii"][r_idx]["views"]["native"]["mean_dJ_foreign"][-1] for s in pb])))
            goal_spec.append(float(np.nanmean([s["radii"][r_idx]["views"]["native"]["goal_specificity"][-1] for s in pb])))
        else:
            for_contr.append(float("nan"))
            goal_spec.append(float("nan"))

    ax_b.bar(x_sz - 0.18, for_contr, width=0.34, color="#DC5842", label="Foreign-goal ΔJ (h=5, r=5cm)")
    ax_b.bar(x_sz + 0.18, goal_spec, width=0.34, color="#059669", label="Goal specificity (Foreign − Toward)")
    ax_b.axhline(0.0, color=INK_DARK, lw=1.0, ls=":")
    ax_b.set_xticks(x_sz)
    ax_b.set_xticklabels([f"wm-{s}" for s in sizes])
    ax_b.set_ylabel("Latent L1 ΔJ")
    ax_b.set_title("Probe B across Scale: Contraction vs Specificity", color=INK_DARK)
    ax_b.legend(fontsize=8, loc="best", frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)

    # Panel C: ObstacleReach Detour Margin (J_straight - min J_detour) across Scale & Views
    for v_key, offset, lbl in (("native", -0.24, "Native"), ("view0", 0.0, "View 0 (Side)"), ("view1", 0.24, "View 1 (Wrist)")):
        margins = []
        for r in all_results:
            pc = r.get("probe_c", [])
            if pc:
                margins.append(float(np.nanmean([s["summary"][v_key]["detour_margin_vs_straight"] for s in pc])))
            else:
                margins.append(float("nan"))
        ax_c.bar(x_sz + offset, margins, width=0.22, color=VIEW_COLORS[v_key], label=lbl)
    ax_c.axhline(0.0, color=INK_DARK, lw=1.0, ls=":")
    ax_c.set_xticks(x_sz)
    ax_c.set_xticklabels([f"wm-{s}" for s in sizes])
    ax_c.set_ylabel("J_pred(straight) − min J_pred(detour)  (>0 prefers detour)")
    ax_c.set_title("Probe C across Scale: ObstacleReach Detour Margin", color=INK_DARK)
    ax_c.legend(fontsize=8, loc="best", frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)

    fig.suptitle(
        f"RoboJEPA World-Model Geometry Across Scale ({' → '.join('wm-' + s for s in sizes)})",
        fontsize=13.5,
        fontweight="bold",
        color=INK_DARK,
        y=0.985,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_png, dpi=220, facecolor=CARD_BG)
    if out_pdf:
        fig.savefig(out_pdf, facecolor=CARD_BG)
    plt.close(fig)


# ── CLI Orchestrator ────────────────────────────────────────────────────────────────────────────────────


def _parse_list(val: str) -> list[str]:
    return [x.strip() for x in val.replace(",", " ").split() if x.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fast Stage-1 RoboJEPA geometry & differentiability probe.")
    p.add_argument("--repo", default=os.environ.get("REPO", ""), help="Path to robo_jepa clone (env: REPO)")
    p.add_argument("--models", default=os.environ.get("MODELS", ""), help="Checkpoint root (env: MODELS)")
    p.add_argument("--task", default=os.environ.get("TASK", "obstacle"), choices=("reach", "obstacle", "objreach", "push"))
    p.add_argument("--seeds", default=os.environ.get("SEEDS", "0,1"), help="Seeds list (env: SEEDS)")
    p.add_argument("--sizes", default=os.environ.get("SIZES", "22m,100m,300m"), help="Model sizes (env: SIZES)")
    p.add_argument("--step", default=os.environ.get("STEP", None), help="Optional checkpoint step (e.g. 300k)")
    p.add_argument("--scene", type=int, default=int(os.environ.get("SCENE", "0")), help="Kitchen scene seed")
    p.add_argument("--paper", type=int, default=int(os.environ.get("PAPER", "1")), help="1 for Table-14 paper env settings")
    p.add_argument("--out-dir", default=os.environ.get("OUT", "outputs/probe_geometry"), help="Output directory (env: OUT)")
    p.add_argument("--device", default=os.environ.get("DEVICE", "cuda"), help="Torch device (default: cuda)")
    p.add_argument("--probes", default="A,B,C", help="Comma-separated subset of A,B,C to run")
    p.add_argument("--skip-sim-fd", action="store_true", help="Skip simulator-encoded finite differences in Probe A")
    p.add_argument("--sim-fd-scales", default="0.02,0.05", help="Comma-separated simulator FD scales in meters")
    p.add_argument("--snapshot-cache", default="", help="Optional pickle path to save/load simulator snapshots")
    p.add_argument("--plot-only", nargs="+", default=None, help="Re-plot probe cards offline from existing probe_*.json files")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    # Offline plotting mode (zero GPU / torch needed)
    if args.plot_only:
        loaded = []
        for jp in args.plot_only:
            with open(jp, "r", encoding="utf-8") as f:
                loaded.append(json.load(f))
        for res in loaded:
            sz = res.get("size", "unknown")
            plot_probe_card(
                res,
                os.path.join(args.out_dir, f"probe_card_{sz}.png"),
                out_pdf=os.path.join(args.out_dir, f"probe_card_{sz}.pdf"),
            )
        plot_cross_size_card(
            loaded,
            os.path.join(args.out_dir, "probe_card.png"),
            out_pdf=os.path.join(args.out_dir, "probe_card.pdf"),
        )
        print(f"[probe] Rendered probe cards to {args.out_dir}")
        return loaded

    if not args.repo or not args.models:
        raise SystemExit("Set REPO and MODELS (via env vars or --repo / --models) to run live pod probes.")

    _setup_pod_paths(args.repo)
    import torch

    if os.environ.get("DETERMINISTIC", "1") == "1":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    _patch_offline_torch_hub()
    from app.robo_jepa.world_model import WorldModel
    import planners as planners_mod

    seeds = [int(x) for x in _parse_list(args.seeds)]
    sizes = _parse_list(args.sizes)
    active_probes = {x.upper() for x in _parse_list(args.probes)}

    t_global = time.time()
    import pickle

    snap_cache = args.snapshot_cache or os.path.join(args.out_dir, "snapshots_cache.pkl")
    sim_fd_scales = tuple(float(x) for x in _parse_list(args.sim_fd_scales)) if args.sim_fd_scales else (0.02, 0.05)
    if snap_cache and os.path.exists(snap_cache):
        print(f"[probe] Loading cached simulator snapshots from {snap_cache} ...")
        with open(snap_cache, "rb") as f:
            snapshots = pickle.load(f)
    else:
        snapshots = collect_sim_snapshots(
            task=args.task,
            seeds=seeds,
            scene=args.scene,
            paper=bool(args.paper),
            run_sim_fd=("A" in active_probes and not args.skip_sim_fd),
            sim_fd_scales=sim_fd_scales,
            run_probe_c=("C" in active_probes),
        )
        if snap_cache:
            with open(snap_cache, "wb") as f:
                pickle.dump(snapshots, f)
            print(f"[probe] Cached simulator snapshots to {snap_cache}")

    all_results: list[dict[str, Any]] = []
    for size in sizes:
        t0 = time.time()
        ckpt_dir, weights_file = _resolve_weights_filename(args.models, size, step=args.step)
        print(f"[probe] Loading wm-{size} from {ckpt_dir}/{weights_file} ...")
        wm = WorldModel.load_pretrained(
            ckpt_dir,
            load_encoder=True,
            load_decoder=False,
            load_compiled=False,
            device=args.device,
            weights_filename=weights_file,
        )
        wm.to(args.device)
        wm.transition_model.eval()
        if wm.encoder is not None:
            wm.encoder.eval()

        valid_seeds = [s for s in seeds if s in snapshots["seeds"]]
        if not valid_seeds:
            raise RuntimeError(f"No valid simulator snapshots collected for task={args.task}, seeds={seeds}, scene={args.scene}")

        # Pre-encode all seed init & goal features for this model
        encoded_init = {}
        encoded_goal = {}
        for s in valid_seeds:
            snap = snapshots["seeds"][s]
            encoded_init[s] = _encode_images_dict(wm, snap["init_images"], args.device)
            encoded_goal[s] = _encode_images_dict(wm, snap["goal_images"], args.device)
        aux_foreign_feat = (
            _encode_images_dict(wm, snapshots["aux_foreign_goal_images"], args.device)
            if "aux_foreign_goal_images" in snapshots
            else None
        )

        size_res: dict[str, Any] = {
            "size": size,
            "checkpoint": os.path.join(ckpt_dir, weights_file),
            "task": args.task,
            "scene": args.scene,
            "paper": bool(args.paper),
            "seeds": valid_seeds,
            "probe_a": [],
            "probe_b": [],
            "probe_c": [],
        }

        for i_s, s in enumerate(valid_seeds):
            snap = snapshots["seeds"][s]
            if "A" in active_probes:
                pa = run_probe_a(wm, planners_mod, snap, encoded_init[s], encoded_goal[s], args.device)
                pa["seed"] = s
                size_res["probe_a"].append(pa)
            if "B" in active_probes:
                foreign_feat = encoded_goal[valid_seeds[(i_s + 1) % len(valid_seeds)]] if len(valid_seeds) > 1 else aux_foreign_feat
                pb = run_probe_b(wm, planners_mod, snap, encoded_init[s], encoded_goal[s], foreign_feat, args.device)
                pb["seed"] = s
                size_res["probe_b"].append(pb)
            if "C" in active_probes and s in snapshots.get("obstacle_routes", {}):
                pc = run_probe_c(wm, planners_mod, snapshots["obstacle_routes"][s], args.device)
                size_res["probe_c"].append(pc)

        size_res["elapsed_s"] = round(time.time() - t0, 2)
        out_json = os.path.join(args.out_dir, f"probe_{size}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(size_res, f, indent=2)
        print(f"[probe] Saved {out_json} ({size_res['elapsed_s']}s)")

        plot_probe_card(
            size_res,
            os.path.join(args.out_dir, f"probe_card_{size}.png"),
            out_pdf=os.path.join(args.out_dir, f"probe_card_{size}.pdf"),
        )
        all_results.append(size_res)

        del wm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = os.path.join(args.out_dir, "probe_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"elapsed_total_s": round(time.time() - t_global, 2), "models": all_results}, f, indent=2)

    plot_cross_size_card(
        all_results,
        os.path.join(args.out_dir, "probe_card.png"),
        out_pdf=os.path.join(args.out_dir, "probe_card.pdf"),
    )
    print(f"[probe] Completed all sizes in {time.time() - t_global:.1f}s -> {args.out_dir}")
    return all_results


if __name__ == "__main__":
    main()
