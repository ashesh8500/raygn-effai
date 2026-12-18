#!/usr/bin/env python3
"""GPU microbenchmark profiling RoboJEPA predictor latency, throughput, and VRAM vs. batch size.

Answers the core batching / compilation question across predictor scales (22M..1B), both eager and
``torch.compile``:

  - Panel A: single-call ``wm.step(..., use_cache=True)`` median latency vs. batch size B (log-log) with OOM ceilings.
  - Panel B: amortized cost per candidate (ms / sample) vs. B, exposing the GPU saturation knee B* and
    how far official CEM (SAMPLES=16) sits from compute saturation.
  - Exact ``h1_rollout_2step_ms`` (``wm_state.repeat(B)`` + ``action_repeat=2`` consecutive ``wm.step`` calls)
    for realistic projected episode wall-clock times of CEM-128, CEM-Heavy, CEM-3, CEM-Official, and Ray-GN.
  - Eager vs. compiled numerical parity check at B=8 (max/mean absolute difference).

Live GPU run (inside RoboJEPA pod env):
    REPO=<robo_jepa> MODELS=<checkpoints> python scripts/profile_predictor_batches.py \
        --sizes 22m,50m,100m,300m,1b --batches 1,8,16,32,64,128,256,512,1024 \
        --modes eager,compiled --precision auto --out-dir outputs/batch_profile

Offline CPU plotting & re-aggregation (zero GPU / torch needed):
    python scripts/profile_predictor_batches.py --plot-only outputs/batch_profile/batch_profile.json \
        --out-dir outputs/batch_profile
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None
    mlines = None
    plt = None
import numpy as np

# ── Constants & Palette (Torch-Free, Offline-Testable) ──────────────────────────────────────────────────

DEFAULT_STEPS: dict[str, str] = {
    "22m": "150k",
    "50m": "120k",
    "100m": "150k",
    "300m": "300k",
    "1b": "300k",
    "2b": "450k",
    "4b": "450k",
    "8b": "300k",
}

SIZE_ORDER: tuple[str, ...] = ("22m", "50m", "100m", "300m", "1b", "2b", "4b", "8b")

CARD_BG = "#FAF9F6"
AX_BG = "#FFFFFF"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
INK_DARK = "#0F172A"
INK_MUTED = "#475569"
OOM_COLOR = "#DC2626"

SIZE_COLORS: dict[str, str] = {
    "22m": "#64748B",
    "50m": "#0891B2",
    "100m": "#D97706",
    "300m": "#059669",
    "1b": "#2563EB",
    "2b": "#7C3AED",
    "4b": "#DB2777",
    "8b": "#991B1B",
}

CSV_COLUMNS: tuple[str, ...] = (
    "size",
    "step",
    "mode",
    "precision",
    "compile_mode",
    "compile_dynamic",
    "batch_size",
    "context_len",
    "action_repeat",
    "embodiment_id",
    "oom",
    "skipped_after_oom",
    "median_ms",
    "mean_ms",
    "std_ms",
    "p90_ms",
    "ms_per_sample",
    "samples_per_sec",
    "h1_median_ms",
    "h1_mean_ms",
    "h1_std_ms",
    "h1_p90_ms",
    "h1_ms_per_sample",
    "h1_samples_per_sec",
    "peak_vram_mb",
    "peak_vram_step_mb",
    "peak_vram_h1_mb",
    "compile_warmup_s",
    "first_call_ms",
    "parity_max_abs_diff",
    "parity_mean_abs_diff",
    "error",
)

# Exact H=1 Reach (5 env steps, action_repeat=2) planner rollout schedules used across the repo:
#   - CEM-128:      SAMPLES=16 x NUM_BATCHES=2 (pop=32), 4 iters/step x 5 steps = 20 iters (640 rollouts/ep)
#   - CEM-Heavy:    SAMPLES=16 x NUM_BATCHES=16 (pop=256), 10 + 4*6 = 34 iters (8,704 rollouts/ep)
#   - CEM-3:        High-width / low-depth 3-iter CEM: pop=1024, 3 iters/step x 5 steps = 15 iters (15,360 rollouts/ep)
#   - CEM-Official: Paper Reach config: SAMPLES=16 x NUM_BATCHES=64 (pop=1024), 15 + 4*10 = 55 iters (56,320 rollouts/ep)
#   - Ray-GN:       H=1 central FD: 1 warm-start (B=1) + 6 iters x (FD B=6 + ray sweep B=6) per step = 5*(1 + 12) calls (365 rollouts/ep max)
PLANNER_SCHEDULES: dict[str, dict[str, Any]] = {
    "CEM-128": {
        "kind": "cem",
        "description": "Reach H=1 (5 steps): pop=32/iter, 4 iters/step (20 iters, 640 rollouts/ep); baseline SAMPLES=16",
        "env_steps": 5,
        "iters_per_ep": 20,
        "pop_per_iter": 32,
        "baseline_batch": 16,
    },
    "CEM-Heavy": {
        "kind": "cem",
        "description": "Reach H=1 (5 steps): pop=256/iter, 10+4*6=34 iters (8,704 rollouts/ep); baseline SAMPLES=16",
        "env_steps": 5,
        "iters_per_ep": 34,
        "pop_per_iter": 256,
        "baseline_batch": 16,
    },
    "CEM-3": {
        "kind": "cem",
        "description": "Reach H=1 (5 steps): pop=1024/iter, 3 iters/step (15 iters, 15,360 rollouts/ep); baseline SAMPLES=16",
        "env_steps": 5,
        "iters_per_ep": 15,
        "pop_per_iter": 1024,
        "baseline_batch": 16,
    },
    "CEM-Official": {
        "kind": "cem",
        "description": "Paper Reach H=1 (5 steps): pop=1024/iter, 15+4*10=55 iters (56,320 rollouts/ep); baseline SAMPLES=16",
        "env_steps": 5,
        "iters_per_ep": 55,
        "pop_per_iter": 1024,
        "baseline_batch": 16,
    },
    "Ray-GN": {
        "kind": "ray_gn",
        "description": "Reach H=1 (5 steps): per step 1 warm-start (B=1) + 6 GN iters x (central FD B=6 + ray sweep B=6) = 365 rollouts/ep max",
        "env_steps": 5,
        "iters_per_ep": 30,
        "calls_per_ep": [(5, 1), (60, 6)],  # (n_sequential_calls, batch_size)
    },
}


# ── Pure-Python Parsing, Statistics, Aggregation & Projections ──────────────────────────────────────────


def parse_csv_list(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.replace(",", " ").split() if tok.strip()]


def parse_step_map(sizes: list[str], raw_steps: str = "") -> dict[str, str]:
    """Resolve checkpoint step per size from DEFAULT_STEPS + optional --steps override."""
    mapping = {s: DEFAULT_STEPS.get(s, "300k") for s in sizes}
    raw = (raw_steps or "").strip()
    if not raw:
        return mapping
    tokens = parse_csv_list(raw)
    if len(tokens) == 1 and ":" not in tokens[0]:
        for s in sizes:
            mapping[s] = tokens[0]
        return mapping
    for tok in tokens:
        if ":" not in tok:
            raise ValueError(f"Invalid --steps entry {tok!r}: expected 'size:step' (e.g. '22m:150k') or a single step")
        sz, st = tok.split(":", 1)
        mapping[sz.strip().lower()] = st.strip()
    return mapping


def summarize_timing_samples(samples_ms: list[float], batch_size: int) -> dict[str, float]:
    """Compute exact summary statistics from per-iteration millisecond timings."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples_ms must be non-empty")
    median_ms = float(np.median(arr))
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    p90_ms = float(np.percentile(arr, 90))
    ms_per_sample = median_ms / float(batch_size)
    samples_per_sec = (1000.0 * float(batch_size) / median_ms) if median_ms > 0.0 else float("inf")
    return {
        "median_ms": round(median_ms, 4),
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(std_ms, 4),
        "p90_ms": round(p90_ms, 4),
        "ms_per_sample": round(ms_per_sample, 5),
        "samples_per_sec": round(samples_per_sec, 2),
    }


def _row_h1_latency_ms(row: dict[str, Any]) -> float | None:
    """Return H=1 rollout batch latency (ms) for a valid row, falling back to action_repeat * median_ms."""
    if row.get("oom") or row.get("error"):
        return None
    h1 = row.get("h1_median_ms")
    if h1 is not None and math.isfinite(float(h1)) and float(h1) > 0:
        return float(h1)
    step_ms = row.get("median_ms")
    if step_ms is not None and math.isfinite(float(step_ms)) and float(step_ms) > 0:
        rep = int(row.get("action_repeat") or 2)
        return float(step_ms) * rep
    return None


def _estimate_batch_latency_ms(
    batch_req: int,
    valid_by_b: dict[int, float],
) -> tuple[float | None, bool]:
    """Lookup exact measured latency or piecewise-linearly interpolate between adjacent measured batch sizes."""
    if not valid_by_b:
        return None, False
    if batch_req in valid_by_b:
        return valid_by_b[batch_req], False
    sorted_bs = sorted(valid_by_b.keys())
    if batch_req < sorted_bs[0]:
        return valid_by_b[sorted_bs[0]], True
    if batch_req > sorted_bs[-1]:
        return None, False
    lo = max(b for b in sorted_bs if b < batch_req)
    hi = min(b for b in sorted_bs if b > batch_req)
    frac = (batch_req - lo) / float(hi - lo)
    t_est = valid_by_b[lo] + frac * (valid_by_b[hi] - valid_by_b[lo])
    return float(t_est), True


def _cost_for_pop_with_chunk(
    pop: int,
    chunk_b: int,
    valid_by_b: dict[int, float],
) -> tuple[float | None, int, bool]:
    """Wall-clock ms for evaluating `pop` independent candidates in chunks of `chunk_b`."""
    t_full, interp_full = _estimate_batch_latency_ms(chunk_b, valid_by_b)
    if t_full is None:
        return None, 0, False
    n_full, rem = divmod(pop, chunk_b)
    total_ms = n_full * t_full
    n_calls = n_full
    interp = interp_full
    if rem > 0:
        t_rem, interp_rem = _estimate_batch_latency_ms(rem, valid_by_b)
        if t_rem is None:
            return None, 0, False
        total_ms += t_rem
        n_calls += 1
        interp = interp or interp_rem
    return total_ms, n_calls, interp


def _project_planners_for_series(valid_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Project sequential-call episode times for CEM-128, CEM-Heavy, CEM-3, CEM-Official, and Ray-GN."""
    valid_by_b: dict[int, float] = {}
    for r in valid_rows:
        t_ms = _row_h1_latency_ms(r)
        if t_ms is not None:
            valid_by_b[int(r["batch_size"])] = t_ms
    if not valid_by_b:
        return {}

    sorted_bs = sorted(valid_by_b.keys())
    max_b = sorted_bs[-1]
    projections: dict[str, dict[str, Any]] = {}

    for pname, spec in PLANNER_SCHEDULES.items():
        if spec["kind"] == "cem":
            iters = int(spec["iters_per_ep"])
            pop = int(spec["pop_per_iter"])
            base_b = min(int(spec["baseline_batch"]), pop)
            total_rollouts = iters * pop

            # Baseline (official SAMPLES=16, if B=16 fits in VRAM; else fallback to largest non-OOM <= 16)
            base_b_eff = base_b if base_b <= max_b else max((b for b in sorted_bs if b <= base_b), default=sorted_bs[0])
            iter_base_ms, calls_base_iter, interp_base = _cost_for_pop_with_chunk(pop, base_b_eff, valid_by_b)

            # Optimal chunk size among measured non-OOM batches <= pop (plus pop itself if <= max_b)
            cand_bs = [b for b in sorted_bs if b <= pop]
            if pop <= max_b and pop not in cand_bs:
                cand_bs.append(pop)
            if not cand_bs:
                cand_bs = [sorted_bs[0]]

            best_chunk = None
            best_iter_ms = float("inf")
            best_calls_iter = 0
            best_interp = False
            for cb in cand_bs:
                ms_val, n_calls, interp_flag = _cost_for_pop_with_chunk(pop, cb, valid_by_b)
                if ms_val is not None and ms_val < best_iter_ms:
                    best_iter_ms = ms_val
                    best_chunk = cb
                    best_calls_iter = n_calls
                    best_interp = interp_flag

            ep_base_s = (iters * iter_base_ms / 1000.0) if iter_base_ms is not None else None
            ep_opt_s = (iters * best_iter_ms / 1000.0) if best_chunk is not None else None
            speedup = (ep_base_s / ep_opt_s) if (ep_base_s and ep_opt_s and ep_opt_s > 0) else None

            projections[pname] = {
                "description": spec["description"],
                "env_steps": spec["env_steps"],
                "iters_per_ep": iters,
                "pop_per_iter": pop,
                "total_rollouts_per_ep": total_rollouts,
                "batch_used_baseline": base_b_eff,
                "batch_used_optimal": best_chunk,
                "seq_calls_baseline": iters * calls_base_iter if iter_base_ms is not None else None,
                "seq_calls_optimal": iters * best_calls_iter if best_chunk is not None else None,
                "projected_ep_s_baseline": round(ep_base_s, 3) if ep_base_s is not None else None,
                "projected_ep_s_optimal": round(ep_opt_s, 3) if ep_opt_s is not None else None,
                "speedup_vs_baseline": round(speedup, 3) if speedup is not None else None,
                "interpolated": bool(interp_base or best_interp),
            }
        else:
            # Ray-GN: fixed sequential small-batch calls [(n_calls, b), ...]
            calls_spec = spec["calls_per_ep"]
            total_ms = 0.0
            total_calls = 0
            total_rollouts = 0
            any_interp = False
            feasible = True
            for n_calls, b_req in calls_spec:
                t_ms, is_interp = _estimate_batch_latency_ms(b_req, valid_by_b)
                if t_ms is None:
                    feasible = False
                    break
                total_ms += n_calls * t_ms
                total_calls += n_calls
                total_rollouts += n_calls * b_req
                any_interp = any_interp or is_interp
            ep_s = (total_ms / 1000.0) if feasible else None
            projections[pname] = {
                "description": spec["description"],
                "env_steps": spec["env_steps"],
                "iters_per_ep": spec["iters_per_ep"],
                "pop_per_iter": None,
                "total_rollouts_per_ep": total_rollouts,
                "batch_used_baseline": 6,
                "batch_used_optimal": 6,
                "seq_calls_baseline": total_calls,
                "seq_calls_optimal": total_calls,
                "projected_ep_s_baseline": round(ep_s, 3) if ep_s is not None else None,
                "projected_ep_s_optimal": round(ep_s, 3) if ep_s is not None else None,
                "speedup_vs_baseline": 1.0 if ep_s is not None else None,
                "interpolated": any_interp,
            }

    return projections


def build_optimal_batches(profile_data: dict[str, Any]) -> dict[str, Any]:
    """Compute per-(size, mode) optimal batch sizes, OOM ceilings, and projected episode wall-clock times."""
    rows = profile_data.get("rows", [])
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in rows:
        sz = str(r["size"])
        md = str(r["mode"])
        grouped.setdefault(sz, {}).setdefault(md, []).append(r)

    ordered_sizes = sorted(
        grouped.keys(),
        key=lambda s: SIZE_ORDER.index(s) if s in SIZE_ORDER else 999,
    )

    summary_by_size: dict[str, Any] = {}
    for sz in ordered_sizes:
        mode_map = grouped[sz]
        sz_entry: dict[str, Any] = {"modes": {}}
        for md, m_rows in mode_map.items():
            m_rows_sorted = sorted(m_rows, key=lambda x: int(x["batch_size"]))
            valid = [
                r for r in m_rows_sorted
                if not r.get("oom") and not r.get("error") and r.get("ms_per_sample") is not None
            ]
            oom_rows = [r for r in m_rows_sorted if r.get("oom")]

            if not valid:
                sz_entry["modes"][md] = {
                    "max_non_oom_batch": None,
                    "first_oom_batch": int(oom_rows[0]["batch_size"]) if oom_rows else None,
                    "optimal_batch_step": None,
                    "optimal_ms_per_sample_step": None,
                    "optimal_batch_h1": None,
                    "optimal_ms_per_sample_h1": None,
                    "saturation_knee_batch": None,
                    "speedup_vs_b1_per_sample": None,
                    "peak_vram_at_optimal_mb": None,
                    "peak_vram_at_max_batch_mb": None,
                    "projected_episodes": {},
                }
                continue

            best_step = min(valid, key=lambda r: float(r["ms_per_sample"]))
            best_step_mps = float(best_step["ms_per_sample"])
            # Saturation knee: smallest batch size within 10% of the minimum ms/sample
            knee_row = next(
                (r for r in valid if float(r["ms_per_sample"]) <= 1.10 * best_step_mps),
                best_step,
            )
            valid_h1 = [r for r in valid if r.get("h1_ms_per_sample") is not None]
            best_h1 = min(valid_h1, key=lambda r: float(r["h1_ms_per_sample"])) if valid_h1 else best_step
            max_row = valid[-1]
            b1_row = next((r for r in valid if int(r["batch_size"]) == 1), None)
            speedup_b1 = (
                round(float(b1_row["ms_per_sample"]) / best_step_mps, 3)
                if b1_row is not None and best_step_mps > 0
                else None
            )

            sz_entry["modes"][md] = {
                "max_non_oom_batch": int(max_row["batch_size"]),
                "first_oom_batch": int(oom_rows[0]["batch_size"]) if oom_rows else None,
                "optimal_batch_step": int(best_step["batch_size"]),
                "optimal_ms_per_sample_step": round(best_step_mps, 5),
                "optimal_batch_h1": int(best_h1["batch_size"]),
                "optimal_ms_per_sample_h1": round(
                    float(best_h1.get("h1_ms_per_sample") or best_h1["ms_per_sample"]), 5
                ),
                "saturation_knee_batch": int(knee_row["batch_size"]),
                "speedup_vs_b1_per_sample": speedup_b1,
                "peak_vram_at_optimal_mb": best_step.get("peak_vram_mb"),
                "peak_vram_at_max_batch_mb": max_row.get("peak_vram_mb"),
                "projected_episodes": _project_planners_for_series(valid),
            }

        # Cross-mode eager vs compiled speedup summary if both present
        if "eager" in sz_entry["modes"] and "compiled" in sz_entry["modes"]:
            em = sz_entry["modes"]["eager"]
            cm = sz_entry["modes"]["compiled"]
            e_mps = em.get("optimal_ms_per_sample_step")
            c_mps = cm.get("optimal_ms_per_sample_step")
            comp_speedup_opt = round(e_mps / c_mps, 3) if (e_mps and c_mps and c_mps > 0) else None
            planner_speedups = {}
            for pname in PLANNER_SCHEDULES:
                ep_e = (em["projected_episodes"].get(pname) or {}).get("projected_ep_s_optimal")
                ep_c = (cm["projected_episodes"].get(pname) or {}).get("projected_ep_s_optimal")
                if ep_e and ep_c and ep_c > 0:
                    planner_speedups[pname] = round(ep_e / ep_c, 3)
            sz_entry["compiled_vs_eager"] = {
                "optimal_ms_per_sample_speedup": comp_speedup_opt,
                "projected_episode_speedups": planner_speedups,
                "parity": (profile_data.get("parity") or {}).get(sz),
            }

        summary_by_size[sz] = sz_entry

    return {
        "metadata": profile_data.get("metadata", {}),
        "sizes": summary_by_size,
    }


def write_profile_csv(rows: list[dict[str, Any]], csv_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


# ── Publication-Grade 2-Panel Scientific Figure ─────────────────────────────────────────────────────────


def _style_ax(ax: Any) -> None:
    ax.set_facecolor(AX_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(colors=INK_MUTED, labelsize=9.5)
    ax.grid(True, which="major", linestyle="--", linewidth=0.65, color=GRID_COLOR, alpha=0.95)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.45, color=GRID_COLOR, alpha=0.55)
    ax.set_axisbelow(True)


def plot_batch_profile(
    profile_data: dict[str, Any],
    out_png: str,
    out_pdf: str | None = None,
) -> None:
    """Render 2-panel scientific batch-profiling figure (Panel A: latency/call, Panel B: ms/candidate)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    })

    rows = profile_data.get("rows", [])
    meta = profile_data.get("metadata", {})

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    all_batches_set: set[int] = set()
    for r in rows:
        sz = str(r["size"])
        md = str(r["mode"])
        all_batches_set.add(int(r["batch_size"]))
        grouped.setdefault(sz, {}).setdefault(md, []).append(r)

    ordered_sizes = sorted(
        grouped.keys(),
        key=lambda s: SIZE_ORDER.index(s) if s in SIZE_ORDER else 999,
    )
    all_batches = sorted(all_batches_set) if all_batches_set else [1, 8, 16, 32, 64, 128, 256, 512, 1024]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.4, 5.8), facecolor=CARD_BG)
    for ax in (ax_a, ax_b):
        _style_ax(ax)

    mode_styles = {
        "eager": {"ls": "-", "marker": "o", "lw": 2.1, "ms": 5.8, "alpha": 0.95},
        "compiled": {"ls": "--", "marker": "^", "lw": 2.1, "ms": 6.2, "alpha": 0.95},
    }

    has_oom = False
    has_compiled = False
    has_eager = False
    min_y_a, max_y_a = float("inf"), 0.0

    for sz in ordered_sizes:
        col = SIZE_COLORS.get(sz, "#334155")
        for md in ("eager", "compiled"):
            m_rows = grouped[sz].get(md)
            if not m_rows:
                continue
            if md == "eager":
                has_eager = True
            elif md == "compiled":
                has_compiled = True
            st = mode_styles.get(md, {"ls": "-", "marker": "s", "lw": 2.0, "ms": 5.5, "alpha": 0.9})
            m_rows_sorted = sorted(m_rows, key=lambda x: int(x["batch_size"]))
            valid = [
                r for r in m_rows_sorted
                if not r.get("oom") and not r.get("error") and r.get("median_ms") is not None
            ]
            oom_rows = [r for r in m_rows_sorted if r.get("oom")]

            if not valid:
                continue

            xs = np.array([int(r["batch_size"]) for r in valid], dtype=np.float64)
            ys_lat = np.array([float(r["median_ms"]) for r in valid], dtype=np.float64)
            ys_mps = np.array([float(r["ms_per_sample"]) for r in valid], dtype=np.float64)
            min_y_a = min(min_y_a, float(np.min(ys_lat)))
            max_y_a = max(max_y_a, float(np.max(ys_lat)))

            # Panel A: latency per call (log-log)
            ax_a.plot(
                xs,
                ys_lat,
                color=col,
                linestyle=st["ls"],
                marker=st["marker"],
                linewidth=st["lw"],
                markersize=st["ms"],
                alpha=st["alpha"],
                zorder=3,
            )

            # Mark first OOM ceiling cleanly
            if oom_rows:
                has_oom = True
                first_oom_b = int(oom_rows[0]["batch_size"])
                last_b = float(xs[-1])
                last_y = float(ys_lat[-1])
                oom_y = last_y * min(first_oom_b / max(last_b, 1.0), 2.2)
                max_y_a = max(max_y_a, oom_y)
                ax_a.plot(
                    [last_b, float(first_oom_b)],
                    [last_y, oom_y],
                    color=OOM_COLOR,
                    linestyle=":",
                    linewidth=1.2,
                    alpha=0.75,
                    zorder=2,
                )
                ax_a.scatter(
                    [float(first_oom_b)],
                    [oom_y],
                    color=OOM_COLOR,
                    marker="X",
                    s=72,
                    edgecolor="#FFFFFF",
                    linewidth=0.7,
                    zorder=5,
                )

            # Panel B: ms per candidate (amortized latency) + star at optimal B*
            ax_b.plot(
                xs,
                ys_mps,
                color=col,
                linestyle=st["ls"],
                marker=st["marker"],
                linewidth=st["lw"],
                markersize=st["ms"],
                alpha=st["alpha"],
                zorder=3,
            )
            best_idx = int(np.argmin(ys_mps))
            ax_b.scatter(
                [xs[best_idx]],
                [ys_mps[best_idx]],
                color=col,
                marker="*",
                s=175,
                edgecolor="#FFFFFF",
                linewidth=0.9,
                zorder=6,
            )

    # Panel A: slope-1 reference line (compute-bound linear scaling)
    if math.isfinite(min_y_a) and max_y_a > 0 and len(all_batches) >= 2:
        x_hi = float(all_batches[-1])
        x_lo = max(16.0, float(all_batches[0])) if x_hi > 16.0 else float(all_batches[0])
        if x_hi > x_lo:
            ref_x = np.array([x_lo, x_hi], dtype=np.float64)
            span = x_hi / x_lo
            end_y = min(max_y_a * 0.65, min_y_a * span * 1.15)
            ref_y = np.array([end_y / span, end_y], dtype=np.float64)
            ax_a.plot(ref_x, ref_y, color="#94A3B8", linestyle="-.", linewidth=1.1, alpha=0.8, zorder=1)
            ax_a.text(
                x_hi * 0.95,
                end_y * 0.86,
                "slope 1 (linear)",
                fontsize=8.0,
                color="#64748B",
                ha="right",
                va="top",
                style="italic",
                bbox={"facecolor": AX_BG, "edgecolor": "none", "alpha": 0.75, "pad": 1.2},
            )

    # Panel B: official CEM SAMPLES=16 reference marker
    if min(all_batches) <= 16 <= max(all_batches):
        ax_b.axvline(16.0, color="#64748B", linestyle=":", linewidth=1.3, alpha=0.85, zorder=1)
        ax_b.text(
            16.0 * 1.12,
            0.96,
            "Official CEM\nSAMPLES=16",
            transform=ax_b.get_xaxis_transform(),
            fontsize=8.0,
            color="#475569",
            va="top",
            ha="left",
            family="DejaVu Sans",
        )

    for ax in (ax_a, ax_b):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(all_batches)
        ax.set_xticklabels([str(b) for b in all_batches])
        ax.set_xlabel("Batch size B (candidates per predictor call)", color=INK_DARK)

    ax_a.set_ylabel("Median latency per wm.step call (ms)", color=INK_DARK)
    ax_a.set_title("A. Single-Call Latency vs. Batch Size", color=INK_DARK, pad=10)

    ax_b.set_ylabel("Amortized cost per candidate (ms / sample)", color=INK_DARK)
    ax_b.set_title("B. Per-Candidate Cost & Saturation Knee (B*)", color=INK_DARK, pad=10)

    # Clean unified legend below both panels (zero overlap with curves)
    handles: list[Any] = []
    for sz in ordered_sizes:
        handles.append(
            mlines.Line2D([], [], color=SIZE_COLORS.get(sz, "#334155"), lw=2.6, label=f"wm-{sz.upper()}")
        )
    if has_eager:
        handles.append(
            mlines.Line2D([], [], color=INK_DARK, lw=2.0, ls="-", marker="o", ms=5.5, label="Eager")
        )
    if has_compiled:
        handles.append(
            mlines.Line2D([], [], color=INK_DARK, lw=2.0, ls="--", marker="^", ms=6.0, label="torch.compile")
        )
    handles.append(
        mlines.Line2D(
            [], [], color=INK_DARK, lw=0, marker="*", ms=10, mfc=INK_DARK, mec="#FFFFFF", label="Optimal B* (min ms/sample)"
        )
    )
    if has_oom:
        handles.append(
            mlines.Line2D(
                [], [], color=OOM_COLOR, lw=0, marker="X", ms=7.5, mfc=OOM_COLOR, mec="#FFFFFF", label="First OOM ceiling"
            )
        )

    gpu_str = meta.get("gpu_name", "GPU")
    prec_str = meta.get("precision_resolved", meta.get("precision", "?"))
    torch_str = meta.get("torch_version", "?")
    ctx_len = meta.get("context_len", 2)
    fig.suptitle(
        f"RoboJEPA Predictor Batch-Size Microbenchmark — {gpu_str} ({prec_str}, T={ctx_len} KV-cache, PyTorch {torch_str})",
        fontsize=12.6,
        fontweight="bold",
        color=INK_DARK,
        y=0.965,
    )

    ncol = min(len(handles), max(4, len(ordered_sizes)))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=ncol,
        fontsize=8.6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )
    fig.tight_layout(rect=[0.01, 0.11, 0.99, 0.92])
    fig.savefig(out_png, dpi=220, facecolor=CARD_BG, bbox_inches="tight")
    if out_pdf:
        fig.savefig(out_pdf, facecolor=CARD_BG, bbox_inches="tight")
    plt.close(fig)


# ── Live GPU Benchmarking Helpers (Lazy Torch Import) ───────────────────────────────────────────────────


def _is_oom_error(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in msg or "cuda error: out of memory" in msg or "cublas_status_alloc_failed" in msg
    )


def _setup_pod_paths(repo: str) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    planners_dir = os.path.join(root, "planners")
    client_dir = os.path.join(repo, "scripts", "deployment", "agents", "world_model")
    for p in (client_dir, os.path.join(repo, "scripts", "deployment"), repo, planners_dir, root):
        if p and p not in sys.path:
            sys.path.insert(0, p)


def _prepare_symlink_ckpt_dir(models_root: str, size: str, step: str) -> tuple[str, dict[str, Any]]:
    """Mirror scripts/run_task.sh symlink layout in a temporary directory for WorldModel.load_pretrained."""
    src_dir = os.path.join(models_root, f"wm-{size}")
    weights_src = os.path.join(src_dir, f"cooldown_{size}_{step}.pth.tar")
    config_src = os.path.join(src_dir, "config.json")
    if not os.path.isfile(weights_src):
        raise FileNotFoundError(f"Missing predictor checkpoint: {weights_src}")
    if not os.path.isfile(config_src):
        raise FileNotFoundError(f"Missing predictor config: {config_src}")

    enc_candidates = [
        os.path.join(src_dir, "encoder.pth.tar"),
        os.path.join(models_root, "vjepa2_1_vitG_384.pt"),
        os.path.join(models_root, "wm-300m", "encoder.pth.tar"),
    ]
    enc_src = next((p for p in enc_candidates if os.path.exists(p)), None)
    if enc_src is None:
        raise FileNotFoundError(f"Missing encoder checkpoint; checked: {enc_candidates}")

    with open(config_src, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tmp_dir = tempfile.mkdtemp(prefix=f"robojepa_prof_{size}_{step}_")
    os.symlink(os.path.abspath(weights_src), os.path.join(tmp_dir, "world_model.pth.tar"))
    os.symlink(os.path.abspath(config_src), os.path.join(tmp_dir, "config.json"))
    os.symlink(os.path.abspath(enc_src), os.path.join(tmp_dir, "encoder.pth.tar"))
    return tmp_dir, cfg


def _build_prefilled_wm_state(
    wm: Any,
    *,
    context_len: int,
    embodiment_id: int,
    amp_dtype: Any,
    device: str = "cuda",
    image_size: tuple[int, int] = (240, 320),
    n_views: int = 2,
) -> tuple[Any, dict[str, Any]]:
    """Build an authentic WorldModelState via wm.encode and prefill its KV cache identically to policy_client.py."""
    import torch
    from app.robo_jepa.world_model import WorldModelState

    rng = np.random.default_rng(2026)
    frames_per_t = []
    with torch.no_grad():
        for _ in range(context_len):
            view_feats = []
            for _v in range(n_views):
                rgb = rng.integers(0, 256, size=(1, image_size[0], image_size[1], 3), dtype=np.uint8)
                feat = wm.encode(rgb, dtype=amp_dtype, device=device, size=image_size)[:, None, None]
                view_feats.append(feat)
            frames_per_t.append(torch.cat(view_feats, dim=2).to(torch.float32))
    curr_features = torch.cat(frames_per_t, dim=1).to(device)  # [1, T, V, H_p, W_p, C]

    shape_info = {
        "encoded_shape": list(curr_features.shape),
        "expected_240x320_shape": [1, context_len, n_views, image_size[0] // 16, image_size[1] // 16, 1664],
    }

    # Offload encoder to CPU right after encoding, matching policy_client.py lines 1138-1140.
    if wm.encoder is not None:
        wm.encoder.to("cpu")
        torch.cuda.empty_cache()

    pred = getattr(wm, "transition_model", None) or getattr(wm, "model")
    emb_list = getattr(pred, "embodiment_list", None) or []
    emb_name = emb_list[embodiment_id] if (0 <= embodiment_id < len(emb_list)) else None

    wm_emb_ids = (
        torch.tensor([[embodiment_id]], dtype=torch.long, device=device)
        if getattr(pred, "is_multiembodiment", False)
        else None
    )
    cam_ids = [0, 2][:n_views] if n_views <= 2 else list(range(n_views))
    wm_camera_ids = (
        torch.tensor([cam_ids], dtype=torch.long, device=device)
        if getattr(pred, "view_map", None) is not None
        else None
    )
    wm_uses_proprio = getattr(pred, "state_tokens", 0) > 0
    proprio_dim = 14 if emb_name == "franka_omron_state_delta" else 7
    wm_poses = torch.zeros((1, context_len, proprio_dim), dtype=torch.float32, device=device) if wm_uses_proprio else None
    wm_dt = (
        torch.ones((1, 1), dtype=torch.float32, device=device)
        if getattr(pred, "use_dt", False)
        else None
    )
    wm_extr = (
        torch.zeros((1, 1, int(getattr(pred, "camera_extrinsics_dim", 6))), dtype=torch.float32, device=device)
        if getattr(pred, "camera_extrinsics_tokens", 0) > 0
        else None
    )

    wm_state = WorldModelState.from_features(
        features=curr_features[:, :1],
        states=wm_poses[:, :1] if wm_poses is not None else None,
        view_map=wm_camera_ids,
        embodiment_ids=wm_emb_ids,
        dt=wm_dt,
    ).to(device)
    if wm_extr is not None:
        wm_state.camera_extrinsics = wm_extr

    # Prefill context_len - 1 transitions identically to policy_client.py lines 1103-1120
    if context_len > 1:
        action_dim_ctx = proprio_dim if emb_name == "franka_omron_state_delta" else 7
        ctx_actions = torch.zeros((1, context_len - 1, action_dim_ctx), dtype=torch.float32, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
            for k in range(context_len - 1):
                _, wm_state = wm.step(
                    ctx_actions[:, k : k + 1],
                    wm_state,
                    no_grad=True,
                    device=device,
                    use_cache=True,
                    batch=100,
                )
                wm_state.features = curr_features[:, k + 1 : k + 2].to(device)
                if wm_uses_proprio and wm_poses is not None:
                    wm_state.states = wm_poses[:, k + 1 : k + 2].to(device)

    shape_info["embodiment_name"] = emb_name
    shape_info["cache_pointer_after_prefill"] = (
        int(wm_state.cache.pointer[0]) if getattr(wm_state, "cache", None) is not None else 0
    )
    return wm_state, shape_info


def _benchmark_one_batch(
    wm: Any,
    base_wm_state: Any,
    *,
    batch_size: int,
    amp_dtype: Any,
    warmup: int,
    iters: int,
    action_repeat: int,
    device: str = "cuda",
    capture_output: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Time both single-step `wm.step` (excluding repeat) and H=1 `action_repeat`-step rollout (including repeat)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(42 + batch_size)
    action_cpu = torch.zeros((batch_size, 1, 7), dtype=torch.float32)
    action_cpu[:, 0, :3] = torch.randn((batch_size, 3), generator=gen) * 0.02
    action_b = action_cpu.to(device)
    action_step = action_b / float(action_repeat)

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    captured: dict[str, Any] | None = None
    first_call_ms: float | None = None

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
        # ── Warmup (triggers TorchDynamo trace + Inductor codegen on first call in compiled mode) ──
        torch.cuda.synchronize()
        t_w0 = time.perf_counter()
        for wi in range(max(0, warmup)):
            state_b = base_wm_state.repeat(batch_size).to(device)
            torch.cuda.synchronize()
            ev_start.record()
            out_w, nxt_w = wm.step(
                action_b,
                state_b,
                no_grad=True,
                device=device,
                use_cache=True,
                batch=max(100, batch_size),
            )
            ev_end.record()
            torch.cuda.synchronize()
            if wi == 0:
                first_call_ms = float(ev_start.elapsed_time(ev_end))
            del out_w, nxt_w, state_b

            # Also warm up the multi-step H=1 cache_size sequence
            hist_w = base_wm_state.repeat(batch_size).to(device)
            for _ in range(action_repeat):
                out_h, hist_w = wm.step(
                    action_step,
                    hist_w,
                    no_grad=True,
                    device=device,
                    use_cache=True,
                    batch=max(100, batch_size),
                )
            del out_h, hist_w
        torch.cuda.synchronize()
        compile_warmup_s = time.perf_counter() - t_w0 if warmup > 0 else 0.0

        # ── Timed 1: pure single `wm.step(..., use_cache=True)` (excluding wm_state.repeat(B)) ──
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        step_times_ms: list[float] = []
        for it in range(iters):
            state_b = base_wm_state.repeat(batch_size).to(device)
            torch.cuda.synchronize()
            ev_start.record()
            out, nxt = wm.step(
                action_b,
                state_b,
                no_grad=True,
                device=device,
                use_cache=True,
                batch=max(100, batch_size),
            )
            ev_end.record()
            torch.cuda.synchronize()
            step_times_ms.append(float(ev_start.elapsed_time(ev_end)))
            if capture_output and it == 0:
                captured = {"step_out": out.detach().float().cpu()}
            del out, nxt, state_b
        peak_vram_step_mb = float(torch.cuda.max_memory_allocated()) / 1e6

        # ── Timed 2: full H=1 rollout batch (`repeat(B)` + `action_repeat` consecutive `wm.step` calls) ──
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        h1_times_ms: list[float] = []
        for it in range(iters):
            torch.cuda.synchronize()
            ev_start.record()
            hist = base_wm_state.repeat(batch_size).to(device)
            out_h1 = None
            for _ in range(action_repeat):
                out_h1, hist = wm.step(
                    action_step,
                    hist,
                    no_grad=True,
                    device=device,
                    use_cache=True,
                    batch=max(100, batch_size),
                )
            ev_end.record()
            torch.cuda.synchronize()
            h1_times_ms.append(float(ev_start.elapsed_time(ev_end)))
            if capture_output and it == 0 and out_h1 is not None:
                if captured is None:
                    captured = {}
                captured["h1_out"] = out_h1.detach().float().cpu()
            del out_h1, hist
        peak_vram_h1_mb = float(torch.cuda.max_memory_allocated()) / 1e6

    del action_b, action_step
    step_stats = summarize_timing_samples(step_times_ms, batch_size)
    h1_stats = summarize_timing_samples(h1_times_ms, batch_size)
    metrics = {
        **step_stats,
        "h1_median_ms": h1_stats["median_ms"],
        "h1_mean_ms": h1_stats["mean_ms"],
        "h1_std_ms": h1_stats["std_ms"],
        "h1_p90_ms": h1_stats["p90_ms"],
        "h1_ms_per_sample": h1_stats["ms_per_sample"],
        "h1_samples_per_sec": h1_stats["samples_per_sec"],
        "peak_vram_step_mb": round(peak_vram_step_mb, 2),
        "peak_vram_h1_mb": round(peak_vram_h1_mb, 2),
        "peak_vram_mb": round(max(peak_vram_step_mb, peak_vram_h1_mb), 2),
        "compile_warmup_s": round(compile_warmup_s, 4),
        "first_call_ms": round(first_call_ms, 4) if first_call_ms is not None else None,
    }
    return metrics, captured


def _compute_parity(ref_tensor: Any, test_tensor: Any) -> dict[str, float]:
    diff = (test_tensor.float() - ref_tensor.float()).abs()
    denom = float(ref_tensor.float().norm().item())
    rel_l2 = float(diff.norm().item()) / max(denom, 1e-12)
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "rel_l2_diff": rel_l2,
    }


def run_gpu_profile(args: argparse.Namespace) -> dict[str, Any]:
    if not args.repo or not args.models:
        raise SystemExit("Set --repo / --models (or REPO / MODELS env vars) for live GPU profiling.")

    _setup_pod_paths(args.repo)

    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import torch
    import run_client

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for live profiling (use --plot-only <json> for CPU plotting).")

    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    run_client.install_turing_gqa_patch()
    run_client._install_offline_hub_patch()

    from app.robo_jepa.world_model import WorldModel

    cap = torch.cuda.get_device_capability()
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_vram_mb = round(torch.cuda.get_device_properties(0).total_memory / 1e6, 1)
    prec_label, amp_dtype = run_client.resolve_precision(args.precision, capability=cap)

    sizes = [s.lower() for s in parse_csv_list(args.sizes)]
    step_map = parse_step_map(sizes, args.steps)
    batches_raw = [int(b) for b in parse_csv_list(args.batches)]
    seen_b: set[int] = set()
    batches: list[int] = []
    for b in batches_raw:
        if b not in seen_b:
            seen_b.add(b)
            batches.append(b)
    if not getattr(args, "keep_batch_order", False):
        batches = sorted(batches)
    modes = [m.lower() for m in parse_csv_list(args.modes)]
    for m in modes:
        if m not in ("eager", "compiled"):
            raise ValueError(f"Unsupported mode {m!r}; expected 'eager' and/or 'compiled'")

    # Ensure eager runs before compiled if both are requested so parity reference is captured cleanly
    if "eager" in modes and "compiled" in modes and modes.index("compiled") < modes.index("eager"):
        modes = ["eager", "compiled"]

    parity_batch = args.parity_batch if args.parity_batch in batches else min(batches, key=lambda b: abs(b - args.parity_batch))

    print(
        f"[profile] GPU={gpu_name} (sm_{cap[0]}{cap[1]}, {gpu_total_vram_mb:.0f} MB) "
        f"torch={torch.__version__} cuda={torch.version.cuda} precision={prec_label} (req={args.precision}) "
        f"compile_mode={args.compile_mode} dynamic={bool(args.compile_dynamic)} deterministic={bool(args.deterministic)}",
        file=sys.stderr,
    )
    print(f"[profile] sizes={sizes} steps={step_map} batches={batches} modes={modes}", file=sys.stderr)

    all_rows: list[dict[str, Any]] = []
    model_specs: dict[str, Any] = {}
    parity_report: dict[str, Any] = {}
    t_all = time.time()

    for size in sizes:
        step = step_map[size]
        tmp_ckpt, cfg = _prepare_symlink_ckpt_dir(args.models, size, step)
        try:
            print(f"\n[profile] === Loading wm-{size} ({step}) ===", file=sys.stderr)
            load_dev = "cpu" if size in ("4b", "8b") else "cuda"
            wm = WorldModel.load_pretrained(
                tmp_ckpt,
                load_encoder=True,
                load_decoder=False,
                load_compiled=False,
                device=load_dev,
            )
            hw_info = run_client.cast_large_predictor_weights(wm, amp_dtype)
            if hw_info.get("half_weights_cast"):
                print(
                    f"[profile] wm-{size}: cast {hw_info['half_weights_modules']} Linear/Conv modules to "
                    f"{hw_info['half_weights_dtype']} ({hw_info['predictor_param_gb_before']} GB -> "
                    f"{hw_info['predictor_param_gb_after']} GB)",
                    file=sys.stderr,
                )
            wm.to("cuda")
            wm.transition_model.eval()
            if wm.encoder is not None:
                wm.encoder.eval()

            n_params = sum(p.numel() for p in wm.transition_model.parameters())
            base_wm_state, shape_info = _build_prefilled_wm_state(
                wm,
                context_len=args.context_len,
                embodiment_id=args.embodiment_id,
                amp_dtype=amp_dtype,
                device="cuda",
            )
            model_specs[size] = {
                "step": step,
                "params": int(n_params),
                "params_m": round(n_params / 1e6, 2),
                "depth": cfg.get("depth"),
                "predictor_embed_dim": cfg.get("predictor_embed_dim"),
                "num_heads": cfg.get("num_heads"),
                "num_kv_heads": cfg.get("num_kv_heads"),
                "grid_height": cfg.get("grid_height"),
                "grid_width": cfg.get("grid_width"),
                "patch_size": cfg.get("patch_size"),
                "embed_dim": cfg.get("embed_dim"),
                "attn_impl": cfg.get("attn_impl"),
                **shape_info,
            }
            print(
                f"[profile] wm-{size}: {n_params / 1e6:.1f}M params, encoded={shape_info['encoded_shape']}, "
                f"emb={shape_info['embodiment_name']!r}, cache_ptr={shape_info['cache_pointer_after_prefill']}",
                file=sys.stderr,
            )

            eager_ref: dict[str, Any] | None = None

            for mode in modes:
                if mode == "compiled":
                    torch._dynamo.reset()
                    comp_info = run_client.compile_predictor_on_wm(
                        wm,
                        mode=args.compile_mode,
                        dynamic=bool(args.compile_dynamic),
                    )
                    print(
                        f"[profile] wm-{size}: compiled predictor (mode={args.compile_mode}, "
                        f"dynamic={bool(args.compile_dynamic)}, targets={comp_info['compiled_targets']}, "
                        f"unwrapped={comp_info['unwrapped_methods']})",
                        file=sys.stderr,
                    )

                oom_hit_batch: int | None = None
                for B in batches:
                    base_row: dict[str, Any] = {
                        "size": size,
                        "step": step,
                        "mode": mode,
                        "precision": prec_label,
                        "compile_mode": args.compile_mode if mode == "compiled" else "",
                        "compile_dynamic": bool(args.compile_dynamic) if mode == "compiled" else "",
                        "batch_size": B,
                        "context_len": args.context_len,
                        "action_repeat": args.action_repeat,
                        "embodiment_id": args.embodiment_id,
                        "oom": False,
                        "skipped_after_oom": False,
                        "error": None,
                    }

                    if oom_hit_batch is not None and B >= oom_hit_batch:
                        base_row["oom"] = True
                        base_row["skipped_after_oom"] = True
                        base_row["error"] = f"skipped after OOM at B={oom_hit_batch}"
                        all_rows.append(base_row)
                        print(
                            f"[profile] wm-{size} {mode:8s} B={B:4d}: OOM (skipped after B={oom_hit_batch})",
                            file=sys.stderr,
                        )
                        continue

                    try:
                        metrics, captured = _benchmark_one_batch(
                            wm,
                            base_wm_state,
                            batch_size=B,
                            amp_dtype=amp_dtype,
                            warmup=args.warmup,
                            iters=args.iters,
                            action_repeat=args.action_repeat,
                            device="cuda",
                            capture_output=(B == parity_batch),
                        )
                        base_row.update(metrics)

                        if B == parity_batch and captured is not None:
                            if mode == "eager":
                                eager_ref = captured
                            elif mode == "compiled" and eager_ref is not None:
                                p_step = _compute_parity(eager_ref["step_out"], captured["step_out"])
                                p_h1 = (
                                    _compute_parity(eager_ref["h1_out"], captured["h1_out"])
                                    if "h1_out" in eager_ref and "h1_out" in captured
                                    else None
                                )
                                base_row["parity_max_abs_diff"] = round(p_step["max_abs_diff"], 6)
                                base_row["parity_mean_abs_diff"] = round(p_step["mean_abs_diff"], 6)
                                parity_report[size] = {
                                    "batch_size": B,
                                    "step_1": p_step,
                                    "h1_rollout": p_h1,
                                }
                                print(
                                    f"[profile] wm-{size} parity@B={B}: step max_abs={p_step['max_abs_diff']:.2e} "
                                    f"mean_abs={p_step['mean_abs_diff']:.2e}",
                                    file=sys.stderr,
                                )

                        print(
                            f"[profile] wm-{size} {mode:8s} B={B:4d}: "
                            f"step={metrics['median_ms']:7.2f} ms ({metrics['ms_per_sample']:.3f} ms/s, "
                            f"{metrics['samples_per_sec']:7.1f} s/s) | "
                            f"h1={metrics['h1_median_ms']:7.2f} ms | "
                            f"vram={metrics['peak_vram_mb']:7.0f} MB | warmup={metrics['compile_warmup_s']:.2f}s",
                            file=sys.stderr,
                        )
                    except Exception as exc:
                        gc.collect()
                        torch.cuda.empty_cache()
                        if _is_oom_error(exc):
                            oom_hit_batch = B
                            base_row["oom"] = True
                            base_row["error"] = str(exc).splitlines()[0][:300]
                            print(
                                f"[profile] wm-{size} {mode:8s} B={B:4d}: CUDA OOM ({base_row['error']})",
                                file=sys.stderr,
                            )
                        else:
                            base_row["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
                            print(
                                f"[profile] wm-{size} {mode:8s} B={B:4d}: ERROR ({base_row['error']})",
                                file=sys.stderr,
                            )
                    all_rows.append(base_row)

            del base_wm_state, wm
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

            # Incremental checkpoint after every completed model size
            _partial = {
                "metadata": {
                    "gpu_name": gpu_name,
                    "gpu_capability": list(cap),
                    "gpu_total_vram_mb": gpu_total_vram_mb,
                    "torch_version": torch.__version__,
                    "cuda_version": getattr(torch.version, "cuda", None),
                    "precision_requested": args.precision,
                    "precision_resolved": prec_label,
                    "compile_mode": args.compile_mode,
                    "compile_dynamic": bool(args.compile_dynamic),
                    "deterministic": bool(args.deterministic),
                    "sizes": sizes,
                    "completed_sizes": list(model_specs.keys()),
                    "steps": step_map,
                    "batches": batches,
                    "modes": modes,
                    "warmup": args.warmup,
                    "iters": args.iters,
                    "context_len": args.context_len,
                    "action_repeat": args.action_repeat,
                    "embodiment_id": args.embodiment_id,
                    "parity_batch": parity_batch,
                    "elapsed_total_s": round(time.time() - t_all, 2),
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                },
                "models": model_specs,
                "parity": parity_report,
                "rows": all_rows,
            }
            if getattr(args, "out_dir", None):
                os.makedirs(args.out_dir, exist_ok=True)
                _tmp_j = os.path.join(args.out_dir, "batch_profile.json.tmp")
                _dst_j = os.path.join(args.out_dir, "batch_profile.json")
                with open(_tmp_j, "w", encoding="utf-8") as _fj:
                    json.dump(_partial, _fj, indent=2)
                os.replace(_tmp_j, _dst_j)
                write_profile_csv(all_rows, os.path.join(args.out_dir, "batch_profile.csv"))
                with open(os.path.join(args.out_dir, "optimal_batches.json"), "w", encoding="utf-8") as _fo:
                    json.dump(build_optimal_batches(_partial), _fo, indent=2)
        finally:
            shutil.rmtree(tmp_ckpt, ignore_errors=True)

    profile_data: dict[str, Any] = {
        "metadata": {
            "gpu_name": gpu_name,
            "gpu_capability": list(cap),
            "gpu_total_vram_mb": gpu_total_vram_mb,
            "torch_version": torch.__version__,
            "cuda_version": getattr(torch.version, "cuda", None),
            "precision_requested": args.precision,
            "precision_resolved": prec_label,
            "compile_mode": args.compile_mode,
            "compile_dynamic": bool(args.compile_dynamic),
            "deterministic": bool(args.deterministic),
            "sizes": sizes,
            "steps": step_map,
            "batches": batches,
            "modes": modes,
            "warmup": args.warmup,
            "iters": args.iters,
            "context_len": args.context_len,
            "action_repeat": args.action_repeat,
            "embodiment_id": args.embodiment_id,
            "parity_batch": parity_batch,
            "elapsed_total_s": round(time.time() - t_all, 2),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "models": model_specs,
        "parity": parity_report,
        "rows": all_rows,
    }
    return profile_data


# ── CLI Entrypoint ──────────────────────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark RoboJEPA predictor latency & VRAM vs. batch size (eager & compiled).")
    p.add_argument("--repo", default=os.environ.get("REPO", ""), help="Path to robo_jepa clone (default: $REPO)")
    p.add_argument("--models", default=os.environ.get("MODELS", ""), help="Checkpoint directory (default: $MODELS)")
    p.add_argument("--out-dir", default="outputs/batch_profile", help="Output directory")
    p.add_argument("--sizes", default="22m,50m,100m,300m,1b", help="Comma-separated predictor sizes")
    p.add_argument("--steps", default="", help="Optional step overrides (e.g. '22m:150k,300m:300k' or '300k')")
    p.add_argument("--batches", default="1,8,16,32,64,128,256,512,1024", help="Comma-separated batch sizes")
    p.add_argument("--keep-batch-order", type=int, default=0, choices=(0, 1), help="Preserve --batches order instead of sorting ascending")
    p.add_argument("--modes", default="eager,compiled", help="Comma-separated modes: eager,compiled")
    p.add_argument("--precision", default="auto", choices=("auto", "fp16", "bf16"), help="Autocast precision")
    p.add_argument("--compile-mode", default="default", help="torch.compile mode (default: 'default')")
    p.add_argument("--compile-dynamic", type=int, default=1, choices=(0, 1), help="torch.compile dynamic=True/False")
    p.add_argument("--warmup", type=int, default=3, help="Warmup iterations per batch size")
    p.add_argument("--iters", type=int, default=10, help="Timed iterations per batch size")
    p.add_argument("--context-len", type=int, default=2, help="KV-cache context length T (default: 2)")
    p.add_argument("--action-repeat", type=int, default=2, help="Consecutive wm.step calls per H=1 rollout (default: 2)")
    p.add_argument("--embodiment-id", type=int, default=2, help="Embodiment id (2=franka_omron, 3=state_delta)")
    p.add_argument("--parity-batch", type=int, default=8, help="Batch size for eager-vs-compiled parity check")
    p.add_argument(
        "--deterministic",
        type=int,
        default=int(os.environ.get("DETERMINISTIC", "0")),
        choices=(0, 1),
        help="Enable deterministic cuDNN/ATen kernels (default: 0 for raw throughput)",
    )
    p.add_argument("--plot-only", default=None, help="CPU-only offline mode: load batch_profile.json and generate outputs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.plot_only:
        with open(args.plot_only, "r", encoding="utf-8") as f:
            profile_data = json.load(f)
    else:
        profile_data = run_gpu_profile(args)
        json_path = os.path.join(args.out_dir, "batch_profile.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(profile_data, f, indent=2)
        print(f"[profile] Wrote {json_path}", file=sys.stderr)

    csv_path = os.path.join(args.out_dir, "batch_profile.csv")
    write_profile_csv(profile_data.get("rows", []), csv_path)

    optimal = build_optimal_batches(profile_data)
    opt_path = os.path.join(args.out_dir, "optimal_batches.json")
    with open(opt_path, "w", encoding="utf-8") as f:
        json.dump(optimal, f, indent=2)

    png_path = os.path.join(args.out_dir, "batch_profile.png")
    pdf_path = os.path.join(args.out_dir, "batch_profile.pdf")
    if plt is not None:
        plot_batch_profile(profile_data, png_path, out_pdf=pdf_path)
        print(
            f"[profile] Outputs ready -> {csv_path}, {opt_path}, {png_path}, {pdf_path}",
            file=sys.stderr,
        )
    else:
        if args.plot_only:
            raise RuntimeError("matplotlib is required for --plot-only")
        print(
            f"[profile] matplotlib not installed; skipped PNG/PDF plot. Outputs ready -> {csv_path}, {opt_path}",
            file=sys.stderr,
        )
    return optimal


if __name__ == "__main__":
    main()
