#!/usr/bin/env python3
"""Unified HSRN & 2xA100 Paired Benchmark Driver for RoboJEPA Optimal Control.

Resumable, crash-safe orchestrator that executes paired multi-task / multi-scale
planner evaluations across:
  - Reach (H=1, 5 steps)
  - ObjectReach (H=1, 5 steps)
  - ObstacleReach (H=5, 18 steps)
  - ObjectPush (H=5, 18 steps)

Every episode runs through the authentic ``scripts/run_task.sh`` pipeline (RoboCasa
env server + ``planners/run_client.py`` + ``ep_ts<seed>_0.npz`` + ``plan_log.jsonl``
+ ``config.txt``).

Key features:
  - Kitchen-stratified canonical setup slicing from ``setups/<task>.txt`` (default)
    or prefix slicing, persisted to ``<out>/selected_setups.json``.
  - Wave-0 auto max-batching via ``--batch-profile optimal_batches.json``:
      * CEM variants: SAMPLES = min(total_candidates, B*(size)),
        NUM_BATCHES = ceil(total_candidates / SAMPLES)  (never hardcodes SAMPLES=16!)
      * Non-CEM planners (gn_smooth, gn_smooth_patch, ray_gn, ...): PLAN_CHUNK = B*(size)
  - Uniform compilation & precision flags (``PLAN_COMPILE``, ``PLAN_PRECISION``,
    ``PLAN_FP32``) exported identically to every planner.
  - Race-free multi-GPU / Slurm sharding (``--shard k/N --gpu g --port-base p``)
    with non-overlapping TCP/MASTER ports.
  - Resumable skip: validates both ``.npz`` integrity and matching ``plan_log.jsonl``
    step count before skipping completed setups; reruns incomplete setups cleanly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# ── Task & Checkpoint Metadata ──────────────────────────────────────────────────────────────────────────

TASK_META: dict[str, dict[str, Any]] = {
    "reach": {"horizon": 1, "steps": 5, "embodiment": 2, "metric": "ncr"},
    "objreach": {"horizon": 1, "steps": 5, "embodiment": 2, "metric": "final"},
    "obstacle": {"horizon": 5, "steps": 18, "embodiment": 3, "metric": "final"},
    "push": {"horizon": 5, "steps": 18, "embodiment": 3, "metric": "final"},
}

CKPT_STEPS: dict[str, str] = {
    "22m": "150k",
    "50m": "120k",
    "100m": "150k",
    "300m": "300k",
    "1b": "300k",
    "2b": "450k",
    "4b": "450k",
    "8b": "300k",
}

# Conservative fallback B* when --batch-profile is omitted
DEFAULT_BATCH_H1: dict[str, int] = {
    "22m": 128,
    "50m": 64,
    "100m": 64,
    "300m": 32,
    "1b": 16,
    "2b": 8,
    "4b": 4,
    "8b": 2,
}
DEFAULT_BATCH_H5: dict[str, int] = {
    "22m": 64,
    "50m": 32,
    "100m": 32,
    "300m": 16,
    "1b": 8,
    "2b": 4,
    "4b": 2,
    "8b": 1,
}


# ── Planner Registry ────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PlannerSpec:
    """Declarative specification for one benchmark planner preset."""

    name: str
    planner: str
    env: dict[str, str] = field(default_factory=dict)
    cem_candidates_per_iter: int | None = None
    is_grad_shooting: bool = False
    default_ball_by_task: dict[str, float] = field(default_factory=dict)
    est_cost_weight: float = 1.0


PLANNER_REGISTRY: dict[str, PlannerSpec] = {
    # ── CEM baselines (auto max-batched from optimal_batches.json) ──
    "cem_official": PlannerSpec(
        name="cem_official",
        planner="cem",
        env={"CEM_ITERS": "15", "STEP_CEM": "10", "CUTOFF": "20", "MAXNORM": "0.30"},
        cem_candidates_per_iter=1024,
        est_cost_weight=56.0,
    ),
    "cem3_r030": PlannerSpec(
        name="cem3_r030",
        planner="cem",
        env={"CEM_ITERS": "3", "STEP_CEM": "3", "CUTOFF": "20", "MAXNORM": "0.30"},
        cem_candidates_per_iter=1024,
        est_cost_weight=15.0,
    ),
    "cem3_r010": PlannerSpec(
        name="cem3_r010",
        planner="cem",
        env={"CEM_ITERS": "3", "STEP_CEM": "3", "CUTOFF": "20", "MAXNORM": "0.10"},
        cem_candidates_per_iter=1024,
        est_cost_weight=15.0,
    ),
    "cem_heavy": PlannerSpec(
        name="cem_heavy",
        planner="cem",
        env={"CEM_ITERS": "10", "STEP_CEM": "6", "CUTOFF": "20", "MAXNORM": "0.30"},
        cem_candidates_per_iter=256,
        est_cost_weight=8.7,
    ),
    "cem128": PlannerSpec(
        name="cem128",
        planner="cem",
        env={"CEM_ITERS": "4", "STEP_CEM": "4", "CUTOFF": "8", "MAXNORM": "0.30"},
        cem_candidates_per_iter=32,
        est_cost_weight=1.0,
    ),
    "cem128_v0": PlannerSpec(
        name="cem128_v0",
        planner="cem",
        env={"VIEW_W": "1,0", "CEM_ITERS": "4", "STEP_CEM": "4", "CUTOFF": "8", "MAXNORM": "0.30"},
        cem_candidates_per_iter=32,
        est_cost_weight=1.0,
    ),
    # ── Autodiff shooting baselines ──
    "lbfgs32_r030": PlannerSpec(
        name="lbfgs32_r030",
        planner="lbfgs",
        env={"PLAN_K": "32", "PLAN_ITERS": "10", "PLAN_LOSS": "l2", "PLAN_BOX": "0", "PLAN_BALL_R": "0.30", "MAXNORM": "0.30"},
        is_grad_shooting=True,
        est_cost_weight=6.0,
    ),
    "lbfgs32_r010": PlannerSpec(
        name="lbfgs32_r010",
        planner="lbfgs",
        env={"PLAN_K": "32", "PLAN_ITERS": "10", "PLAN_LOSS": "l2", "PLAN_BOX": "0", "PLAN_BALL_R": "0.10", "MAXNORM": "0.10"},
        is_grad_shooting=True,
        est_cost_weight=6.0,
    ),
    # ── Gauss-Newton step-length / trust-region / smoothing variants ──
    "gn_plain": PlannerSpec(
        name="gn_plain",
        planner="gn",
        env={"GN_ITERS": "10", "GN_EPS": "0.01", "GN_SIGMA": "0", "PLAN_BOX": "0"},
        default_ball_by_task={"reach": 0.30, "objreach": 0.10, "obstacle": 0.30, "push": 0.30},
        est_cost_weight=0.8,
    ),
    "gn_ls_backtrack": PlannerSpec(
        name="gn_ls_backtrack",
        planner="gn_ls_backtrack",
        env={"PLAN_LOSS": "l1", "PLAN_FD_MODE": "central", "PLAN_FD_STEP": "0.02", "PLAN_GN_ITERS": "6", "PLAN_BOX": "0"},
        default_ball_by_task={"reach": 0.30, "objreach": 0.10, "obstacle": 0.30, "push": 0.30},
        est_cost_weight=1.0,
    ),
    "gn_ls_seq": PlannerSpec(
        name="gn_ls_seq",
        planner="gn_ls_seq",
        env={"PLAN_LOSS": "l1", "PLAN_FD_MODE": "central", "PLAN_FD_STEP": "0.02", "PLAN_GN_ITERS": "6", "PLAN_BOX": "0"},
        default_ball_by_task={"reach": 0.30, "objreach": 0.10, "obstacle": 0.30, "push": 0.30},
        est_cost_weight=1.2,
    ),
    "gn_tr": PlannerSpec(
        name="gn_tr",
        planner="gn_tr",
        env={"PLAN_LOSS": "l1", "PLAN_FD_MODE": "central", "PLAN_FD_STEP": "0.02", "PLAN_GN_ITERS": "6", "PLAN_BOX": "0"},
        default_ball_by_task={"reach": 0.30, "objreach": 0.10, "obstacle": 0.30, "push": 0.30},
        est_cost_weight=1.0,
    ),
    "gn_smooth": PlannerSpec(
        name="gn_smooth",
        planner="gn",
        env={"GN_ITERS": "10", "GN_SIGMA": "0.20", "GN_SAMPLES": "32", "GN_SIGMA_DECAY": "0.7", "PLAN_BOX": "0"},
        default_ball_by_task={"reach": 0.30, "objreach": 0.10, "obstacle": 0.30, "push": 0.30},
        est_cost_weight=2.0,
    ),
    "gn_smooth_patch": PlannerSpec(
        name="gn_smooth_patch",
        planner="gn",
        env={
            "GN_ITERS": "10",
            "GN_SIGMA": "0.20",
            "GN_SAMPLES": "32",
            "GN_SIGMA_DECAY": "0.7",
            "PLAN_PATCH_POW": "4",
            "PLAN_BOX": "0",
        },
        default_ball_by_task={"reach": 0.30, "objreach": 0.10, "obstacle": 0.30, "push": 0.30},
        est_cost_weight=2.0,
    ),
    # ── Ray-GN & Multi-step H=5 variants ──
    "ray_gn_r030": PlannerSpec(
        name="ray_gn_r030",
        planner="gn_fd",
        env={
            "PLAN_LOSS": "l1",
            "PLAN_BOX": "0",
            "PLAN_BALL_R": "0.30",
            "MAXNORM": "0.30",
            "PLAN_FD_MODE": "central",
            "PLAN_FD_STEP": "0.02",
            "PLAN_GN_ITERS": "6",
        },
        est_cost_weight=0.6,
    ),
    "ray_gn_r010": PlannerSpec(
        name="ray_gn_r010",
        planner="gn_fd",
        env={
            "PLAN_LOSS": "l1",
            "PLAN_BOX": "0",
            "PLAN_BALL_R": "0.10",
            "MAXNORM": "0.10",
            "PLAN_FD_MODE": "central",
            "PLAN_FD_STEP": "0.02",
            "PLAN_GN_ITERS": "6",
        },
        est_cost_weight=0.6,
    ),
    "ray_gn_patch_r010": PlannerSpec(
        name="ray_gn_patch_r010",
        planner="gn_fd",
        env={
            "PLAN_LOSS": "l1",
            "PLAN_BOX": "0",
            "PLAN_BALL_R": "0.10",
            "MAXNORM": "0.10",
            "PLAN_FD_MODE": "central",
            "PLAN_FD_STEP": "0.02",
            "PLAN_GN_ITERS": "6",
            "PLAN_PATCH_POW": "4",
        },
        est_cost_weight=0.6,
    ),
    "ray_gn_h5": PlannerSpec(
        name="ray_gn_h5",
        planner="gn_fd",
        env={
            "PLAN_LOSS": "l1",
            "PLAN_BOX": "0",
            "PLAN_BALL_R": "0.30",
            "MAXNORM": "0.30",
            "PLAN_FD_MODE": "forward",
            "PLAN_FD_STEP": "0.03",
            "PLAN_GN_ITERS": "4",
            "PLAN_MAX_ROLLOUTS": "140",
        },
        est_cost_weight=1.8,
    ),
    "ray_gn_patch_h5": PlannerSpec(
        name="ray_gn_patch_h5",
        planner="gn_fd",
        env={
            "PLAN_LOSS": "l1",
            "PLAN_BOX": "0",
            "PLAN_BALL_R": "0.30",
            "MAXNORM": "0.30",
            "PLAN_FD_MODE": "forward",
            "PLAN_FD_STEP": "0.03",
            "PLAN_GN_ITERS": "4",
            "PLAN_MAX_ROLLOUTS": "140",
            "PLAN_PATCH_POW": "4",
        },
        est_cost_weight=1.8,
    ),
    "cem_gn_v0": PlannerSpec(
        name="cem_gn_v0",
        planner="cem_gn",
        env={
            "VIEW_W": "1,0",
            "PLAN_LOSS": "l1",
            "PLAN_PROPOSAL_N": "64",
            "PLAN_TOP_M": "2",
            "PLAN_FD_MODE": "forward",
            "PLAN_FD_STEP": "0.03",
            "PLAN_GN_ITERS": "2",
            "PLAN_MAX_ROLLOUTS": "160",
        },
        est_cost_weight=2.0,
    ),
    "grid_oracle_r010": PlannerSpec(
        name="grid_oracle_r010",
        planner="grid_oracle",
        env={
            "PLAN_BOX": "0.10",
            "MAXNORM": "0.30",
            "GRID_N": "5",
            "GRID_LEVELS": "3",
        },
        est_cost_weight=1.5,
    ),
    "grid_oracle_patch_r010": PlannerSpec(
        name="grid_oracle_patch_r010",
        planner="grid_oracle",
        env={
            "PLAN_BOX": "0.10",
            "MAXNORM": "0.30",
            "GRID_N": "5",
            "GRID_LEVELS": "3",
            "PLAN_PATCH_POW": "4",
        },
        est_cost_weight=1.5,
    ),
}

WAVE_SPECS: dict[str, dict[str, Any]] = {
    "2a_reach_300m": {
        "tasks": ["reach"],
        "sizes": ["300m"],
        "planners": [
            "cem_official",
            "cem3_r030",
            "cem3_r010",
            "cem_heavy",
            "cem128",
            "lbfgs32_r030",
            "lbfgs32_r010",
            "gn_plain",
            "gn_ls_backtrack",
            "gn_ls_seq",
            "gn_tr",
            "gn_smooth",
            "gn_smooth_patch",
            "ray_gn_r030",
            "ray_gn_r010",
            "ray_gn_patch_r010",
            "grid_oracle_r010",
            "grid_oracle_patch_r010",
        ],
    },
    "2a_reach_scales": {
        "tasks": ["reach"],
        "sizes": ["22m", "50m", "100m", "300m", "1b", "2b"],
        "planners": [
            "cem128",
            "cem_heavy",
            "gn_plain",
            "gn_smooth",
            "gn_smooth_patch",
            "ray_gn_r030",
            "ray_gn_r010",
            "ray_gn_patch_r010",
        ],
    },
    "2b_objreach": {
        "tasks": ["objreach"],
        "sizes": ["300m", "1b"],
        "planners": [
            "cem3_r030",
            "cem3_r010",
            "cem128",
            "lbfgs32_r030",
            "lbfgs32_r010",
            "gn_plain",
            "gn_ls_backtrack",
            "gn_ls_seq",
            "gn_tr",
            "gn_smooth",
            "gn_smooth_patch",
            "ray_gn_r030",
            "ray_gn_r010",
            "ray_gn_patch_r010",
            "grid_oracle_r010",
            "grid_oracle_patch_r010",
        ],
    },
    "2c_obstacle": {
        "tasks": ["obstacle"],
        "sizes": ["300m", "1b"],
        "planners": [
            "cem128",
            "cem128_v0",
            "gn_smooth",
            "gn_smooth_patch",
            "ray_gn_h5",
            "ray_gn_patch_h5",
            "cem_gn_v0",
        ],
    },
    "2d_push": {
        "tasks": ["push"],
        "sizes": ["300m", "1b"],
        "planners": [
            "cem128",
            "cem128_v0",
            "gn_smooth",
            "gn_smooth_patch",
            "ray_gn_h5",
            "ray_gn_patch_h5",
            "cem_gn_v0",
        ],
    },
    "custom": {
        "tasks": [],
        "sizes": [],
        "planners": [],
    },
}


# ── Stratified Canonical Setup Slicing ──────────────────────────────────────────────────────────────────


def load_canonical_setups(task: str, setups_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Parse setups/<task>.txt into ordered list of {scene, seed, object} dicts."""
    base = Path(setups_dir) if setups_dir is not None else (REPO_ROOT / "setups")
    path = base / f"{task}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Canonical setup file not found: {path}")

    setups: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 2:
                raise ValueError(f"Invalid line in {path}: {line!r}")
            setups.append(
                {
                    "scene": int(parts[0]),
                    "seed": int(parts[1]),
                    "object": parts[2] if len(parts) >= 3 else None,
                }
            )
    return setups


def select_setups(
    task: str,
    n_setups: int | None = 20,
    selection: str = "stratified",
    setups_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Deterministically slice canonical setups using kitchen-stratified round-robin or prefix.

    In ``stratified`` mode, setups are bucketed by kitchen ``scene`` (in ascending scene order)
    and drawn round-robin (scene 0, 1, 2, ..., cycling) until ``n_setups`` are selected.
    This guarantees n=20 spans ALL 10 kitchens on reach/obstacle/push and ALL 9 kitchens +
    ALL 3 object classes on objreach.
    """
    all_rows = load_canonical_setups(task, setups_dir=setups_dir)
    if n_setups is None or n_setups >= len(all_rows):
        return list(all_rows)
    if n_setups <= 0:
        raise ValueError(f"n_setups must be positive, got {n_setups}")

    if selection == "prefix":
        return list(all_rows[:n_setups])
    if selection != "stratified":
        raise ValueError(f"Unknown selection mode: {selection!r} (expected 'stratified' or 'prefix')")

    buckets: dict[int, list[dict[str, Any]]] = {}
    for row in all_rows:
        buckets.setdefault(int(row["scene"]), []).append(row)
    scene_order = sorted(buckets.keys())
    cursors = {sc: 0 for sc in scene_order}

    selected: list[dict[str, Any]] = []
    while len(selected) < n_setups:
        progressed = False
        for sc in scene_order:
            cur = cursors[sc]
            if cur < len(buckets[sc]):
                selected.append(buckets[sc][cur])
                cursors[sc] = cur + 1
                progressed = True
                if len(selected) >= n_setups:
                    break
        if not progressed:
            break
    return selected


def group_setups_for_execution(
    task: str,
    setups: Sequence[dict[str, Any]],
    batch_scenes: bool = False,
) -> list[tuple[int, str | None, list[dict[str, Any]]]]:
    """Group setups into minimal run_task.sh invocations.

    When ``batch_scenes=True``:
      - ``reach`` and ``obstacle`` pass ``seed`` (kitchen) per task JSON, so ALL setups run in ONE
        process (1x torch.compile instead of 10x per-kitchen reloads).
      - ``objreach`` pins ``--object_reach_target_kitchen_id`` per server but dynamically switches
        ``object_reach_object_name`` per task JSON, so setups sharing a kitchen merge into 1 process.
      - ``push`` pins ``--object_push_target_kitchen_id`` per server, grouping by kitchen scene.
    """
    if not batch_scenes:
        return [
            (sc, obj, [{"scene": sc, "seed": sd, "object": obj} for sd in seeds])
            for sc, obj, seeds in group_setups_by_kitchen(setups)
        ]
    if task in ("reach", "obstacle") and setups:
        first_sc = int(setups[0]["scene"])
        return [(first_sc, None, [dict(s) for s in setups])]
    groups: dict[int, list[dict[str, Any]]] = {}
    order: list[int] = []
    for s in setups:
        sc = int(s["scene"])
        if sc not in groups:
            groups[sc] = []
            order.append(sc)
        groups[sc].append(dict(s))
    return [(sc, groups[sc][0].get("object"), groups[sc]) for sc in order]


def group_setups_by_kitchen(setups: Sequence[dict[str, Any]]) -> list[tuple[int, str | None, list[int]]]:
    """Group setups by (scene, object) preserving deterministic order for run_task.sh invocations."""
    groups: dict[tuple[int, str | None], list[int]] = {}
    order: list[tuple[int, str | None]] = []
    for s in setups:
        key = (int(s["scene"]), s.get("object"))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(int(s["seed"]))
    return [(sc, obj, groups[(sc, obj)]) for (sc, obj) in order]


# ── Wave-0 Optimal Batch Profile Lookup ─────────────────────────────────────────────────────────────────


def _extract_batch_int(val: Any, horizon: int = 1) -> int | None:
    if isinstance(val, (int, np.integer)) and int(val) > 0:
        return int(val)
    if isinstance(val, float) and math.isfinite(val) and int(val) > 0:
        return int(val)
    if isinstance(val, dict):
        # Match Wave-0 profile_predictor_batches.py optimal_batches.json keys + general keys
        keys = (
            ("optimal_batch_h1", "optimal_batch_step", "B_star", "b_star", "optimal_batch", "max_non_oom_batch", "max_batch", "batch_size", "batch", "PLAN_CHUNK")
            if horizon == 1
            else ("optimal_batch_h5", "optimal_batch_step", "B_star", "b_star", "optimal_batch", "max_non_oom_batch", "max_batch", "batch_size", "batch", "PLAN_CHUNK")
        )
        for k in keys:
            if k in val and val[k] is not None:
                found = _extract_batch_int(val[k], horizon=horizon)
                if found is not None:
                    return found
    return None


def load_batch_profile(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Batch profile JSON not found: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Batch profile must be a JSON object, got {type(data).__name__}")
    return data


def lookup_optimal_batch(
    profile: dict[str, Any] | None,
    size: str,
    horizon: int = 1,
    precision: str | None = None,
    compiled: int = 1,
) -> int:
    """Resolve optimal batch size B*(size[, horizon, precision, compiled]) from Wave-0 optimal_batches.json.

    Natively supports ``scripts/profile_predictor_batches.py``'s exact output schema:
      ``{"metadata": ..., "sizes": {<sz>: {"modes": {"compiled": {"optimal_batch_h1": ...}, "eager": ...}}}}``
    as well as flat maps (``{"22m": 256}``), horizon-nested maps (``{"22m": {"H1": 256, "H5": 64}}``),
    dict entries with ``B_star``/``optimal_batch``/``max_batch``, wrapped ``optimal_batches`` /
    ``results`` / ``profiles`` tables, and compound keys (``"22m_H1"``, ``"300m_bf16"``).
    """
    sz = size.lower()
    prec = precision.lower() if precision else None
    mode_pref = ("compiled", "eager") if int(compiled) else ("eager", "compiled")

    if profile:
        # Unwrap optional container key if top-level holds metadata + table
        table: Any = profile
        for wrap in ("sizes", "optimal_batches", "batches", "results", "profiles"):
            if wrap in profile:
                table = profile[wrap]
                break

        # Case 1: list of profile records [{"size": "22m", "horizon": 1, "B_star": 256}, ...]
        if isinstance(table, list):
            candidates = [r for r in table if isinstance(r, dict) and str(r.get("size", "")).lower() == sz]
            for filt in (
                lambda r: int(r.get("horizon", -1)) == horizon and (not prec or str(r.get("precision", "")).lower() == prec),
                lambda r: int(r.get("horizon", -1)) == horizon,
                lambda r: True,
            ):
                for rec in candidates:
                    if filt(rec):
                        b = _extract_batch_int(rec, horizon=horizon)
                        if b is not None:
                            return b

        # Case 2: dictionary lookup
        if isinstance(table, dict):
            norm = {str(k).lower(): v for k, v in table.items()}
            # Check compound keys first: e.g. "300m_h1_bf16", "300m_h1", "300m_bf16"
            compound_keys: list[str] = []
            if prec:
                compound_keys.extend([f"{sz}_h{horizon}_{prec}", f"{sz}_{horizon}_{prec}", f"{sz}_{prec}"])
            compound_keys.extend([f"{sz}_h{horizon}", f"{sz}_{horizon}"])
            for ck in compound_keys:
                if ck in norm:
                    b = _extract_batch_int(norm[ck], horizon=horizon)
                    if b is not None:
                        return b

            if sz in norm:
                entry = norm[sz]
                if isinstance(entry, dict):
                    enorm = {str(k).lower(): v for k, v in entry.items()}
                    # Exact profile_predictor_batches.py schema: entry["modes"]["compiled"|"eager"]
                    if "modes" in enorm and isinstance(enorm["modes"], dict):
                        mnorm = {str(k).lower(): v for k, v in enorm["modes"].items()}
                        for mkey in mode_pref:
                            if mkey in mnorm:
                                b = _extract_batch_int(mnorm[mkey], horizon=horizon)
                                if b is not None:
                                    return b
                    # Nested by horizon (and optionally precision)
                    for hk in (f"h{horizon}", str(horizon)):
                        if hk in enorm:
                            sub = enorm[hk]
                            if prec and isinstance(sub, dict) and prec in {str(k).lower() for k in sub}:
                                snorm = {str(k).lower(): v for k in sub}
                                b = _extract_batch_int(snorm[prec], horizon=horizon)
                                if b is not None:
                                    return b
                            b = _extract_batch_int(sub, horizon=horizon)
                            if b is not None:
                                return b
                    if prec and prec in enorm:
                        b = _extract_batch_int(enorm[prec], horizon=horizon)
                        if b is not None:
                            return b
                b = _extract_batch_int(entry, horizon=horizon)
                if b is not None:
                    return b

    defaults = DEFAULT_BATCH_H5 if horizon >= 5 else DEFAULT_BATCH_H1
    return defaults.get(sz, 16 if horizon == 1 else 8)


def compute_cem_batching(total_candidates: int, b_star: int) -> tuple[int, int]:
    """Compute (SAMPLES, NUM_BATCHES) from Wave-0 B*(size): SAMPLES = min(C, B*), NUM_BATCHES = ceil(C / SAMPLES)."""
    if total_candidates < 1 or b_star < 1:
        raise ValueError(f"total_candidates ({total_candidates}) and b_star ({b_star}) must be >= 1")
    samples = min(int(total_candidates), int(b_star))
    num_batches = int(math.ceil(total_candidates / samples))
    return samples, num_batches


# ── Sharding & Port Assignment ──────────────────────────────────────────────────────────────────────────


def parse_shard(shard_str: str | None, shard_base: int = 0) -> tuple[int, int]:
    """Parse --shard k/N into 0-indexed (shard_idx, num_shards).

    Default shard_base=0 accepts 0/N..(N-1)/N (and 1/1 as single shard 0).
    With shard_base=1, accepts 1/N..N/N mapped to 0..(N-1).
    """
    if not shard_str:
        return 0, 1
    parts = shard_str.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard format {shard_str!r}; expected k/N (e.g. 0/2 or 1/2)")
    k, n = int(parts[0]), int(parts[1])
    if n < 1:
        raise ValueError(f"Shard count N must be >= 1, got {n}")
    if n == 1 and k in (0, 1):
        return 0, 1
    if shard_base == 0:
        if not (0 <= k < n):
            raise ValueError(
                f"0-indexed --shard {shard_str!r} requires 0 <= k < N (or pass --shard-base 1 for 1-indexed shards)"
            )
        return k, n
    if shard_base == 1:
        if not (1 <= k <= n):
            raise ValueError(f"1-indexed --shard {shard_str!r} requires 1 <= k <= N")
        return k - 1, n
    raise ValueError(f"shard_base must be 0 or 1, got {shard_base}")


def assign_jobs_to_shard(jobs: Sequence[dict[str, Any]], shard_idx: int, num_shards: int) -> list[dict[str, Any]]:
    """Deterministically partition jobs across shards using greedy LPT load balancing."""
    if num_shards <= 1:
        return list(jobs)
    indexed = list(enumerate(jobs))
    # Sort descending by estimated weight (tie-broken by original index for determinism)
    indexed.sort(key=lambda pair: (-float(pair[1].get("est_weight", 1.0)), pair[0]))
    loads = [0.0] * num_shards
    bins: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(num_shards)]
    for orig_i, job in indexed:
        target = min(range(num_shards), key=lambda b: (loads[b], b))
        bins[target].append((orig_i, job))
        loads[target] += float(job.get("est_weight", 1.0))
    chosen = sorted(bins[shard_idx], key=lambda pair: pair[0])
    return [job for _, job in chosen]


# ── Resumable Completion Check ──────────────────────────────────────────────────────────────────────────


def _valid_npz_steps(npz_path: Path, expected_steps: int) -> bool:
    if not npz_path.is_file() or npz_path.stat().st_size == 0:
        return False
    try:
        with np.load(npz_path, allow_pickle=True) as z:
            for key in (
                "env_info_object_push_reward",
                "env_info_object_reach_reward",
                "env_info_reach_reward",
                "env_rewards",
            ):
                if key in z.files:
                    arr = np.asarray(z[key])
                    return arr.size >= expected_steps and bool(np.all(np.isfinite(arr)))
    except Exception:
        return False
    return False


def _valid_plan_log_for_seed(log_path: Path, seed: int, expected_steps: int) -> bool:
    if not log_path.is_file() or log_path.stat().st_size == 0:
        return False
    calls: list[dict[str, Any]] = []
    try:
        with open(log_path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if rec.get("seed") == seed:
                    calls.append(rec)
    except Exception:
        return False
    if not calls:
        return False
    starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
    last_ep = calls[starts[-1] :] if starts else calls
    if len(last_ep) < expected_steps:
        return False
    return int(last_ep[-1].get("global_step", -1)) >= expected_steps - 1


def is_setup_complete(run_dir: Path, scene: int, seed: int, expected_steps: int) -> bool:
    """Return True iff run_dir contains a valid completed .npz and matching plan_log.jsonl for (scene, seed)."""
    if not run_dir.is_dir():
        return False

    # Pattern 1: standard scripts/run_task.sh output (<run_dir>/ep_ts<seed>_0.npz + <run_dir>/plan_log.jsonl)
    npz_std = run_dir / f"ep_ts{seed}_0.npz"
    log_std = run_dir / "plan_log.jsonl"
    if _valid_npz_steps(npz_std, expected_steps) and _valid_plan_log_for_seed(log_std, seed, expected_steps):
        return True

    # Pattern 2: per-setup subdir layout (<run_dir>/s<scene>_<seed>/ep_0.npz + plan_log.jsonl)
    sub = run_dir / f"s{scene}_{seed}"
    if sub.is_dir():
        for npz_cand in (sub / "ep_0.npz", sub / f"ep_ts{seed}_0.npz"):
            if _valid_npz_steps(npz_cand, expected_steps):
                for log_cand in (sub / "plan_log.jsonl", log_std):
                    if _valid_plan_log_for_seed(log_cand, seed, expected_steps):
                        return True
    return False


# ── Command & Environment Assembly ──────────────────────────────────────────────────────────────────────


def build_planner_env(
    spec: PlannerSpec,
    task: str,
    size: str,
    b_star: int,
    compiled: int,
    precision: str,
    tag: str,
    gpu: str,
    port: int,
    repo: str,
    models: str,
    out_dir: str,
    scene: int,
    obj: str | None,
    cem_roofline: int = 0,
) -> dict[str, str]:
    """Assemble exact environment variables passed to scripts/run_task.sh."""
    env: dict[str, str] = {
        "REPO": repo,
        "MODELS": models,
        "OUT": out_dir,
        "TASK": task,
        "PAPER": "1",
        "SCENE": str(scene),
        "TAG": tag,
        "GPU": str(gpu),
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PORT": str(port),
        "FAST_SERVER_WAIT": "1",
        "PLANNER": spec.planner,
        "PLAN_COMPILE": str(int(compiled)),
        "PLAN_CEM_ROOFLINE": str(int(cem_roofline)),
        # planners/run_client.py resolve_precision() accepts 'auto', 'fp16', 'bf16'; fp32 is controlled via PLAN_FP32=1
        "PLAN_PRECISION": "auto" if precision == "fp32" else precision,
        "PLAN_FP32": "1" if precision == "fp32" else "0",
    }
    if obj:
        env["OBJECT"] = obj

    # Apply planner preset defaults
    env.update(spec.env)

    # Task-specific ball radius if planner didn't hardcode PLAN_BALL_R
    if task in spec.default_ball_by_task and "PLAN_BALL_R" not in env:
        r = spec.default_ball_by_task[task]
        env["PLAN_BALL_R"] = f"{r:.2f}"
        env["MAXNORM"] = f"{r:.2f}"

    # Wave-0 auto max-batching
    if spec.cem_candidates_per_iter is not None:
        samples, num_batches = compute_cem_batching(spec.cem_candidates_per_iter, b_star)
        env["SAMPLES"] = str(samples)
        env["NUM_BATCHES"] = str(num_batches)
    else:
        env["PLAN_CHUNK"] = str(b_star)
        if spec.is_grad_shooting:
            k_val = int(env.get("PLAN_K", "8"))
            env["PLAN_GRAD_CHUNK"] = str(min(k_val, max(1, b_star // 4)))

    return env


def format_command_preview(env_vars: dict[str, str], size: str, step: str, seeds: Sequence[int]) -> str:
    """Format a copy-pasteable shell preview string for --dry-run."""
    key_order = [
        "TASK",
        "PAPER",
        "SCENE",
        "OBJECT",
        "TAG",
        "GPU",
        "PORT",
        "PLANNER",
        "PLAN_COMPILE",
        "PLAN_PRECISION",
        "PLAN_FP32",
        "PLAN_CEM_ROOFLINE",
        "SETUP_TUPLES",
        "SAMPLES",
        "NUM_BATCHES",
        "CEM_ITERS",
        "STEP_CEM",
        "CUTOFF",
        "PLAN_CHUNK",
        "PLAN_GRAD_CHUNK",
        "PLAN_K",
        "PLAN_ITERS",
        "PLAN_LOSS",
        "PLAN_BOX",
        "PLAN_BALL_R",
        "MAXNORM",
        "PLAN_PATCH_POW",
        "VIEW_W",
    ]
    emitted: set[str] = set()
    parts: list[str] = []
    for k in key_order:
        if k in env_vars:
            parts.append(f"{k}={shlex.quote(env_vars[k])}")
            emitted.add(k)
    for k in sorted(env_vars):
        if k not in emitted and k not in ("REPO", "MODELS", "OUT", "CUDA_VISIBLE_DEVICES", "FAST_SERVER_WAIT"):
            parts.append(f"{k}={shlex.quote(env_vars[k])}")
    seeds_str = " ".join(str(s) for s in seeds)
    return " ".join(parts) + f" bash scripts/run_task.sh {size} {step} {seeds_str}"


def build_execution_plan(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic list of sharded run_task.sh invocations and setup selection manifest."""
    wave = WAVE_SPECS[args.wave]
    tasks = _parse_csv(args.tasks) if args.tasks else list(wave["tasks"])
    sizes = _parse_csv(args.sizes) if args.sizes else list(wave["sizes"])
    planners = _parse_csv(args.planners) if args.planners else list(wave["planners"])

    if not tasks or not sizes or not planners:
        raise ValueError(
            f"Wave {args.wave!r} requires non-empty tasks ({tasks}), sizes ({sizes}), and planners ({planners}). "
            "Pass --tasks, --sizes, --planners explicitly for --wave custom."
        )

    for t in tasks:
        if t not in TASK_META:
            raise ValueError(f"Unknown task {t!r}; expected one of {sorted(TASK_META)}")
    for pl in planners:
        if pl not in PLANNER_REGISTRY:
            raise ValueError(f"Unknown planner {pl!r}; expected one of {sorted(PLANNER_REGISTRY)}")

    profile = load_batch_profile(args.batch_profile)
    shard_idx, num_shards = parse_shard(args.shard, shard_base=args.shard_base)

    selection_manifest: dict[str, Any] = {
        "wave": args.wave,
        "selection": args.selection,
        "n_setups": args.n_setups,
        "compiled": int(args.compiled),
        "precision": args.precision,
        "batch_profile": str(args.batch_profile) if args.batch_profile else None,
        "tasks": {},
    }
    task_setups: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        chosen = select_setups(t, n_setups=args.n_setups, selection=args.selection, setups_dir=args.setups_dir)
        task_setups[t] = chosen
        selection_manifest["tasks"][t] = {
            "n_selected": len(chosen),
            "kitchens_covered": sorted({int(s["scene"]) for s in chosen}),
            "objects_covered": sorted({str(s["object"]) for s in chosen if s.get("object")}),
            "setups": chosen,
        }

    # Build top-level (task, size, planner) jobs
    all_jobs: list[dict[str, Any]] = []
    for t in tasks:
        horizon = TASK_META[t]["horizon"]
        steps = TASK_META[t]["steps"]
        for sz in sizes:
            step_ckpt = CKPT_STEPS.get(sz)
            if not step_ckpt:
                raise ValueError(f"No canonical checkpoint step registered for size {sz!r}")
            b_star = lookup_optimal_batch(profile, sz, horizon=horizon, precision=args.precision, compiled=args.compiled)
            for pl_name in planners:
                spec = PLANNER_REGISTRY[pl_name]
                base_tag = f"{args.tag_prefix}{sz}_{pl_name}"
                all_jobs.append(
                    {
                        "task": t,
                        "horizon": horizon,
                        "expected_steps": steps,
                        "size": sz,
                        "step": step_ckpt,
                        "planner_name": pl_name,
                        "spec": spec,
                        "b_star": b_star,
                        "base_tag": base_tag,
                        "est_weight": spec.est_cost_weight * (3.5 if horizon >= 5 else 1.0) * (2.2 if sz in ("1b", "2b") else 1.0),
                    }
                )

    # Determine race-free sharding mode
    shard_mode = args.shard_mode
    if shard_mode == "auto":
        shard_mode = "jobs" if (num_shards == 1 or len(all_jobs) >= num_shards) else "setups"

    if shard_mode == "jobs":
        shard_jobs = assign_jobs_to_shard(all_jobs, shard_idx, num_shards)
    else:
        shard_jobs = list(all_jobs)

    out_root = Path(args.out_dir)
    invocations: list[dict[str, Any]] = []
    port_cursor = 0

    for job in shard_jobs:
        t = job["task"]
        sz = job["size"]
        step_ckpt = job["step"]
        spec: PlannerSpec = job["spec"]
        b_star = job["b_star"]
        expected_steps = job["expected_steps"]

        setups_for_job = list(task_setups[t])
        tag = job["base_tag"]
        if shard_mode == "setups" and num_shards > 1:
            setups_for_job = [s for i, s in enumerate(setups_for_job) if i % num_shards == shard_idx]
            tag = f"{tag}_shard{shard_idx}of{num_shards}"

        run_dir = out_root / f"{t}_paper" / tag
        batch_scenes_mode = getattr(args, "batch_scenes", "auto")
        if batch_scenes_mode == "auto":
            batch_scenes = os.environ.get("FINAL_SUITE_BATCH_SCENES", "0").strip() == "1"
        else:
            batch_scenes = batch_scenes_mode == "1"
        grouped = group_setups_for_execution(t, setups_for_job, batch_scenes=batch_scenes)

        for scene, obj, setup_items in grouped:
            pending_items: list[dict[str, Any]] = []
            skipped_seeds: list[int] = []
            for item in setup_items:
                sc_i = int(item["scene"])
                sd_i = int(item["seed"])
                if not args.force and is_setup_complete(run_dir, scene=sc_i, seed=sd_i, expected_steps=expected_steps):
                    skipped_seeds.append(sd_i)
                else:
                    pending_items.append(item)
            pending_seeds = [int(it["seed"]) for it in pending_items]

            port = int(args.port_base) + (port_cursor % 150)
            if pending_seeds:
                port_cursor += 1
            cem_roof_mode = getattr(args, "cem_roofline", "auto")
            if cem_roof_mode == "auto":
                env_override = os.environ.get("PLAN_CEM_ROOFLINE")
                if env_override is not None and env_override.strip() in ("0", "1"):
                    cem_roof_val = int(env_override.strip())
                else:
                    cem_roof_val = 1 if str(args.wave).startswith("2") else 0
            else:
                cem_roof_val = int(cem_roof_mode)

            env_vars = build_planner_env(
                spec=spec,
                task=t,
                size=sz,
                b_star=b_star,
                compiled=args.compiled,
                precision=args.precision,
                tag=tag,
                gpu=args.gpu,
                port=port,
                repo=args.repo,
                models=args.models,
                out_dir=str(out_root),
                scene=scene,
                obj=obj,
                cem_roofline=cem_roof_val,
            )
            if batch_scenes and pending_items:
                tuples = [
                    f"{int(it['scene'])}:{int(it['seed'])}:{it['object']}"
                    if it.get("object")
                    else f"{int(it['scene'])}:{int(it['seed'])}"
                    for it in pending_items
                ]
                env_vars["SETUP_TUPLES"] = " ".join(tuples)
            invocations.append(
                {
                    "task": t,
                    "size": sz,
                    "step": step_ckpt,
                    "planner_name": job["planner_name"],
                    "tag": tag,
                    "b_star": b_star,
                    "scene": scene,
                    "object": obj,
                    "pending_seeds": pending_seeds,
                    "skipped_seeds": skipped_seeds,
                    "run_dir": str(run_dir),
                    "port": port,
                    "env": env_vars,
                    "cmd_preview": format_command_preview(env_vars, sz, step_ckpt, pending_seeds)
                    if pending_seeds
                    else f"[SKIP complete] {tag} scene={scene} seeds={skipped_seeds}",
                }
            )

    return invocations, selection_manifest


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in raw.replace(",", " ").split() if tok.strip()]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified HSRN & 2xA100 Paired RoboJEPA Benchmark Driver.")
    p.add_argument(
        "--wave",
        choices=tuple(WAVE_SPECS.keys()),
        default="2a_reach_300m",
        help="Named benchmark wave (default: 2a_reach_300m)",
    )
    p.add_argument("--tasks", default="", help="Optional comma-separated task override (reach,objreach,obstacle,push)")
    p.add_argument("--sizes", default="", help="Optional comma-separated model size override (e.g. 22m,300m,1b)")
    p.add_argument("--planners", default="", help="Optional comma-separated planner override from registry")
    p.add_argument("--n-setups", type=int, default=20, help="Number of canonical setups per task (default: 20)")
    p.add_argument(
        "--selection",
        choices=("stratified", "prefix"),
        default="stratified",
        help="Setup selection strategy (default: stratified round-robin across kitchens)",
    )
    p.add_argument("--setups-dir", default=str(REPO_ROOT / "setups"), help="Directory containing setups/<task>.txt")
    p.add_argument("--batch-profile", default="", help="Path to Wave-0 optimal_batches.json")
    p.add_argument("--compiled", type=int, choices=(0, 1), default=1, help="Export PLAN_COMPILE=0|1 uniformly (default: 1)")
    p.add_argument(
        "--cem-roofline",
        choices=("auto", "0", "1"),
        default="auto",
        help="GPU-resident KV repeat & no per-batch gc.collect() for CEM (auto: 1 on Wave 2, 0 on custom EffAI baseline)",
    )
    p.add_argument(
        "--batch-scenes",
        choices=("auto", "0", "1"),
        default="auto",
        help="Run all scenes/objects of a planner in minimal server processes via SETUP_TUPLES (auto: reads FINAL_SUITE_BATCH_SCENES)",
    )
    p.add_argument(
        "--precision",
        choices=("fp16", "bf16", "fp32"),
        default="fp16",
        help="Export PLAN_PRECISION uniformly to all planners (default: fp16)",
    )
    p.add_argument("--shard", default="0/1", help="Shard spec k/N (0-indexed default, e.g. 0/2 and 1/2)")
    p.add_argument("--shard-base", type=int, choices=(0, 1), default=0, help="Shard index base: 0 (default) or 1")
    p.add_argument(
        "--shard-mode",
        choices=("auto", "jobs", "setups"),
        default="auto",
        help="Sharding granularity (default: auto = whole jobs if len(jobs)>=N else setups with _shard suffix)",
    )
    p.add_argument("--gpu", default=os.environ.get("GPU", "0"), help="GPU index (default: 0)")
    p.add_argument("--port-base", type=int, default=7400, help="Base TCP port for env server (uses [port_base, port_base+150))")
    p.add_argument("--tag-prefix", default="", help="Optional prefix prepended to run tags")
    p.add_argument("--repo", default=os.environ.get("REPO", ""), help="Path to robo_jepa clone (env: REPO)")
    p.add_argument("--models", default=os.environ.get("MODELS", ""), help="Checkpoint root (env: MODELS)")
    p.add_argument("--out-dir", default=os.environ.get("OUT", "outputs/final_suite"), help="Output directory (env: OUT)")
    p.add_argument("--force", action="store_true", help="Ignore existing completed runs and rerun all setups")
    p.add_argument("--dry-run", action="store_true", help="Print exact commands & job count without executing")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    invocations, manifest = build_execution_plan(args)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for mp in (out_root / "selected_setups.json", out_root / f"selected_setups_{args.wave}.json"):
        _tmp_m = out_root / f".{mp.name}.{os.getpid()}.tmp"
        with open(_tmp_m, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        os.replace(_tmp_m, mp)
    manifest_path = out_root / f"selected_setups_{args.wave}.json"

    pending = [inv for inv in invocations if inv["pending_seeds"]]
    skipped_total = sum(len(inv["skipped_seeds"]) for inv in invocations)
    pending_episodes = sum(len(inv["pending_seeds"]) for inv in pending)

    print(
        f"[final_suite] wave={args.wave} shard={args.shard} gpu={args.gpu} port_base={args.port_base} "
        f"compiled={args.compiled} precision={args.precision}"
    )
    print(
        f"[final_suite] invocations={len(pending)} pending ({pending_episodes} episodes), "
        f"skipped={skipped_total} completed episodes | manifest={manifest_path}"
    )

    if args.dry_run:
        for i, inv in enumerate(invocations, 1):
            print(f"[{i:03d}/{len(invocations):03d}] {inv['cmd_preview']}")
        return 0

    if not args.repo or not args.models:
        raise SystemExit("Set --repo and --models (or REPO / MODELS env vars) to execute live runs.")

    run_task_script = REPO_ROOT / "scripts" / "run_task.sh"
    status_log = out_root / f"suite_status_{args.wave}_shard{args.shard.replace('/', 'of')}.jsonl"
    failures: list[dict[str, Any]] = []

    for idx, inv in enumerate(pending, 1):
        cmd = ["bash", str(run_task_script), inv["size"], inv["step"], *(str(s) for s in inv["pending_seeds"])]
        proc_env = os.environ.copy()
        proc_env.update(inv["env"])
        t0 = time.time()
        print(f"\n[final_suite] ({idx}/{len(pending)}) START {inv['cmd_preview']}", flush=True)
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=proc_env, check=False)
        elapsed = round(time.time() - t0, 2)
        record = {
            "timestamp": time.time(),
            "task": inv["task"],
            "size": inv["size"],
            "planner": inv["planner_name"],
            "tag": inv["tag"],
            "scene": inv["scene"],
            "object": inv["object"],
            "seeds": inv["pending_seeds"],
            "port": inv["port"],
            "gpu": args.gpu,
            "returncode": res.returncode,
            "elapsed_s": elapsed,
        }
        with open(status_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        if res.returncode != 0:
            print(
                f"[final_suite] ERROR rc={res.returncode} ({elapsed}s) for {inv['tag']} scene={inv['scene']} seeds={inv['pending_seeds']}",
                file=sys.stderr,
                flush=True,
            )
            failures.append(record)
        else:
            print(f"[final_suite] DONE ({elapsed}s) {inv['tag']} scene={inv['scene']}", flush=True)

    if failures:
        print(f"[final_suite] Completed with {len(failures)} failed invocation(s); see {status_log}", file=sys.stderr)
        return 1
    print(f"[final_suite] All {len(pending)} invocation(s) completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
