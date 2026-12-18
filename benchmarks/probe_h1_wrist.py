#!/usr/bin/env python3
"""H=1 Wrist-Camera Goal-Free Contraction & Directional Sensitivity Probe (300M & 1B).

Directly answers the question: on H=1 tasks (Reach and ObjectReach, embodiment_id=2,
action_repeat=2) where RoboJEPA retains both the fixed side camera (View 0) and the
wrist camera (View 1), does moving *away* from the physical goal still lower the
predicted latent L1 cost (goal-independent wrist contraction)?

For each setup at reset t = 0:
  1. Extract base-frame end-effector displacement to goal: delta_p = p_goal - p_0
     (plus exact RoboCasa simulator distance metric d_phys, tracking object distance
     and object_fell on ObjectReach).
  2. Construct a deterministic right-handed orthonormal frame (d_goal, d_orth1, d_orth2)
     via Gram-Schmidt from cardinal axes, and probe radii r in {0.02, ..., 0.30} m along:
       - zero:   0
       - toward: +r * d_goal
       - away:   -r * d_goal
       - orth_0..3: +/-r * d_orth1, +/-r * d_orth2
  3. Predicted cost (exact H=1 planning path: WorldModel.step, action_repeat=2,
     use_cache=True): evaluate Delta J_pred(u) = J_pred(u) - J_pred(0) for Dual (0.5/0.5),
     View 0 (side only), and View 1 (wrist only) against BOTH the true goal and a
     swapped foreign goal (preferring same-kitchen peers).
  4. Realized simulator cost (unless --skip-sim-real): execute zero, toward, away, and
     orth_0 at every radius in the resettable RoboCasa env, encode realized frames with
     ViT-G, record physical distance delta Delta d_phys and Delta J_real per view, and
     reset back to t = 0.

Outputs:
  - h1_wrist_probe_<task>_<size>.json   per-(task, size) raw setup & summary records
  - h1_wrist_probe_summary.csv          tidy summary table across (task, size, view, radius)
  - h1_wrist_probe.png / .pdf           publication multi-panel diagnostic figure

Offline plotting (CPU-only, no torch/RoboCasa needed):
  python scripts/probe_h1_wrist.py --plot-only out/h1_wrist_probe_*.json --out-dir out
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planners.probe_geometry import (  # noqa: E402
    AX_BG,
    CARD_BG,
    GRID_COLOR,
    INK_DARK,
    INK_MUTED,
    SPINE_COLOR,
    _build_wm_state,
    _encode_images_dict,
    _extract_images,
    _patch_offline_torch_hub,
    _reset_kwargs,
    _resolve_weights_filename,
    _setup_pod_paths,
    _style_ax,
    create_inprocess_env,
)

# ── Constants ────────────────────────────────────────────────────────────────────────────────────────────

DEFAULT_RADII: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
REAL_SIM_DIRECTIONS: tuple[str, ...] = ("toward", "away", "orth_0")
ORTH_DIRECTIONS: tuple[str, ...] = ("orth_0", "orth_1", "orth_2", "orth_3")
ALL_PROBE_DIRECTIONS: tuple[str, ...] = ("toward", "away", "orth_0", "orth_1", "orth_2", "orth_3")
VIEWS: tuple[str, ...] = ("dual", "view0", "view1")
VIEW_LABELS: dict[str, str] = {
    "dual": "Dual (0.5 / 0.5)",
    "view0": "View 0 (Side)",
    "view1": "View 1 (Wrist)",
}
VIEW_COLORS: dict[str, str] = {
    "dual": "#0F172A",
    "view0": "#2563EB",
    "view1": "#DC5842",
}
CKPT_STEP: dict[str, str] = {
    "22m": "150k",
    "50m": "120k",
    "100m": "150k",
    "300m": "300k",
    "1b": "300k",
    "2b": "450k",
    "4b": "450k",
    "8b": "300k",
}


# ── Pure-NumPy Geometry, Setup Loading & Metrics (CPU-Only, Offline-Testable) ───────────────────────────


def parse_csv_tokens(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.replace(",", " ").split() if tok.strip()]


def load_task_setups(
    task: str,
    n_setups: int | None = None,
    selection: str = "prefix",
    setups_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load setups from setups/<task>.txt as [{scene, seed, object}]."""
    base_dir = Path(setups_dir) if setups_dir is not None else (REPO_ROOT / "setups")
    path = base_dir / f"{task}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Setup file not found: {path}")

    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed setup line in {path}: {line!r}")
            scene = int(parts[0])
            seed = int(parts[1])
            obj = parts[2] if len(parts) >= 3 else None
            rows.append({"scene": scene, "seed": seed, "object": obj})

    if n_setups is None or n_setups >= len(rows):
        return rows
    if n_setups <= 0:
        raise ValueError(f"n_setups must be positive, got {n_setups}")

    if selection == "prefix":
        return rows[:n_setups]
    if selection == "stratified":
        buckets: dict[int, list[dict[str, Any]]] = {}
        order: list[int] = []
        for row in rows:
            sc = row["scene"]
            if sc not in buckets:
                buckets[sc] = []
                order.append(sc)
            buckets[sc].append(row)
        out: list[dict[str, Any]] = []
        idx = {sc: 0 for sc in order}
        while len(out) < n_setups:
            progressed = False
            for sc in order:
                if idx[sc] < len(buckets[sc]):
                    out.append(buckets[sc][idx[sc]])
                    idx[sc] += 1
                    progressed = True
                    if len(out) >= n_setups:
                        break
            if not progressed:
                break
        return out
    raise ValueError(f"Unknown selection mode: {selection!r} (expected 'prefix' or 'stratified')")


def build_probe_frame(delta_p: np.ndarray | Sequence[float]) -> dict[str, np.ndarray]:
    """Construct a deterministic right-handed orthonormal basis aligned with delta_p.

    Returns:
      - d_goal:    unit vector delta_p / ||delta_p||
      - d_orth1:   unit vector perpendicular to d_goal via Gram-Schmidt from the
                   cardinal axis least aligned with d_goal
      - d_orth2:   unit vector d_goal x d_orth1
      - orth_dirs: [4, 3] array [+d_orth1, -d_orth1, +d_orth2, -d_orth2]
    """
    vec = np.asarray(delta_p, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"delta_p contains non-finite values: {vec}")
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        raise ValueError(f"delta_p norm too small to define a goal direction: {norm}")

    d_goal = vec / norm

    # Deterministic cardinal axis with minimal |dot(e_i, d_goal)| (ties broken x < y < z)
    cardinals = np.eye(3, dtype=np.float64)
    ref_idx = int(np.argmin(np.abs(d_goal)))
    e_ref = cardinals[ref_idx]

    v1 = e_ref - float(np.dot(e_ref, d_goal)) * d_goal
    v1_norm = float(np.linalg.norm(v1))
    if v1_norm < 1e-12:
        raise RuntimeError("Gram-Schmidt failed to construct a perpendicular vector")
    d_orth1 = v1 / v1_norm

    d_orth2 = np.cross(d_goal, d_orth1)
    d_orth2 = d_orth2 / float(np.linalg.norm(d_orth2))

    orth_dirs = np.stack([d_orth1, -d_orth1, d_orth2, -d_orth2], axis=0)
    return {
        "d_goal": d_goal,
        "d_orth1": d_orth1,
        "d_orth2": d_orth2,
        "orth_dirs": orth_dirs,
    }


def build_probe_actions(
    delta_p: np.ndarray | Sequence[float],
    radii: Sequence[float] = DEFAULT_RADII,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, np.ndarray]]:
    """Build deterministic H=1 probe action matrix [1 + 6 * len(radii), 3] (float32).

    Index 0 is the zero baseline action [0, 0, 0]. For each radius r > 0, appends:
      toward (+r d_goal), away (-r d_goal), orth_0 (+r d_orth1),
      orth_1 (-r d_orth1), orth_2 (+r d_orth2), orth_3 (-r d_orth2).
    """
    radii_f = [float(r) for r in radii]
    if not radii_f or any(not (math.isfinite(r) and r > 0.0) for r in radii_f):
        raise ValueError(f"All radii must be positive finite floats, got {radii_f}")

    frame = build_probe_frame(delta_p)
    d_goal = frame["d_goal"]
    orth_dirs = frame["orth_dirs"]

    actions_list: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    specs: list[dict[str, Any]] = [
        {"index": 0, "kind": "zero", "radius_m": 0.0, "unit_dir": [0.0, 0.0, 0.0]}
    ]

    for r in radii_f:
        dir_entries = [
            ("toward", d_goal),
            ("away", -d_goal),
            ("orth_0", orth_dirs[0]),
            ("orth_1", orth_dirs[1]),
            ("orth_2", orth_dirs[2]),
            ("orth_3", orth_dirs[3]),
        ]
        for kind, u_dir in dir_entries:
            idx = len(actions_list)
            actions_list.append(r * u_dir)
            specs.append(
                {
                    "index": idx,
                    "kind": kind,
                    "radius_m": r,
                    "unit_dir": [float(x) for x in u_dir],
                }
            )

    actions = np.stack(actions_list, axis=0).astype(np.float32)
    return actions, specs, frame


def select_foreign_indices(setups: Sequence[dict[str, Any]]) -> list[int | None]:
    """Choose a deterministic swapped/foreign goal index for each setup.

    Prefers another setup in the same kitchen (and same object when present) to isolate
    goal-independent contraction from kitchen background differences; falls back to
    cyclic batch rotation if a kitchen has only one setup, or None when len(setups) == 1.
    """
    n = len(setups)
    if n <= 1:
        return [None] * n

    by_group: dict[tuple[int, str | None], list[int]] = {}
    by_scene: dict[int, list[int]] = {}
    for i, s in enumerate(setups):
        by_group.setdefault((int(s["scene"]), s.get("object")), []).append(i)
        by_scene.setdefault(int(s["scene"]), []).append(i)

    foreign: list[int | None] = []
    for i, s in enumerate(setups):
        grp = by_group[(int(s["scene"]), s.get("object"))]
        if len(grp) > 1:
            pos = grp.index(i)
            foreign.append(grp[(pos + 1) % len(grp)])
            continue
        sc_list = by_scene[int(s["scene"])]
        if len(sc_list) > 1:
            pos = sc_list.index(i)
            foreign.append(sc_list[(pos + 1) % len(sc_list)])
            continue
        foreign.append((i + 1) % n)
    return foreign


def _finite_arr(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return arr[np.isfinite(arr)]


def _safe_stat(values: Sequence[float], fn) -> float:
    arr = _finite_arr(values)
    return float(fn(arr)) if arr.size > 0 else float("nan")


def summarize_h1_wrist_results(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute headline statistics per (task, size, view, radius_m) from setup records."""
    task = str(result["task"])
    size = str(result["size"])
    radii = [float(r) for r in result["radii_m"]]
    setups = result.get("setups", [])

    rows: list[dict[str, Any]] = []
    for view in VIEWS:
        for r in radii:
            r_key = f"{r:.4f}"
            dj_pred_toward: list[float] = []
            dj_pred_away: list[float] = []
            dj_pred_orth: list[float] = []
            dj_pred_for_all: list[float] = []
            dj_pred_for_away: list[float] = []
            dj_pred_for_dir_neg: list[float] = []
            disc_pred: list[float] = []
            toward_beats_away_pred: list[float] = []

            dj_real_toward: list[float] = []
            dj_real_away: list[float] = []
            dj_real_orth: list[float] = []
            dj_real_for_away: list[float] = []
            disc_real: list[float] = []
            toward_beats_away_real: list[float] = []
            d_phys_toward_cm: list[float] = []
            d_phys_away_cm: list[float] = []
            d_phys_orth_cm: list[float] = []
            fell_toward: list[float] = []
            fell_away: list[float] = []

            for rec in setups:
                pred_r = rec.get("predicted", {}).get(r_key)
                if not pred_r:
                    continue
                v_real = pred_r["real_goal"][view]
                v_for = pred_r["foreign_goal"][view]

                t_val = float(v_real["toward"])
                a_val = float(v_real["away"])
                o_vals = [float(v_real[k]) for k in ORTH_DIRECTIONS if k in v_real]
                f_vals = [float(v_for[k]) for k in ALL_PROBE_DIRECTIONS if k in v_for]
                fa_val = float(v_for["away"])

                dj_pred_toward.append(t_val)
                dj_pred_away.append(a_val)
                if o_vals:
                    dj_pred_orth.append(float(np.mean(o_vals)))
                if f_vals:
                    dj_pred_for_all.append(float(np.mean(f_vals)))
                    dj_pred_for_dir_neg.extend([1.0 if fv < 0.0 else 0.0 for fv in f_vals])
                dj_pred_for_away.append(fa_val)
                disc_pred.append(a_val - t_val)
                toward_beats_away_pred.append(1.0 if t_val < a_val else 0.0)

                real_r = (rec.get("realized") or {}).get(r_key)
                if real_r:
                    rv_real = real_r["real_goal"][view]
                    rt_val = float(rv_real["toward"])
                    ra_val = float(rv_real["away"])
                    ro_val = float(rv_real["orth_0"])
                    dj_real_toward.append(rt_val)
                    dj_real_away.append(ra_val)
                    dj_real_orth.append(ro_val)
                    disc_real.append(ra_val - rt_val)
                    toward_beats_away_real.append(1.0 if rt_val < ra_val else 0.0)

                    rv_for = (real_r.get("foreign_goal") or {}).get(view)
                    if rv_for and "away" in rv_for:
                        dj_real_for_away.append(float(rv_for["away"]))

                    phys = real_r.get("physical", {})
                    if "toward" in phys and math.isfinite(phys["toward"].get("delta_d_phys_m", float("nan"))):
                        d_phys_toward_cm.append(100.0 * float(phys["toward"]["delta_d_phys_m"]))
                    if "away" in phys and math.isfinite(phys["away"].get("delta_d_phys_m", float("nan"))):
                        d_phys_away_cm.append(100.0 * float(phys["away"]["delta_d_phys_m"]))
                    if "orth_0" in phys and math.isfinite(phys["orth_0"].get("delta_d_phys_m", float("nan"))):
                        d_phys_orth_cm.append(100.0 * float(phys["orth_0"]["delta_d_phys_m"]))
                    if "toward" in phys and "object_fell" in phys["toward"]:
                        fell_toward.append(1.0 if phys["toward"]["object_fell"] else 0.0)
                    if "away" in phys and "object_fell" in phys["away"]:
                        fell_away.append(1.0 if phys["away"]["object_fell"] else 0.0)

            n_valid = len(dj_pred_away)
            away_arr = _finite_arr(dj_pred_away)
            anti_goal_count = int(np.sum(away_arr < 0.0)) if away_arr.size else 0
            anti_goal_rate = float(anti_goal_count / away_arr.size) if away_arr.size else float("nan")

            real_away_arr = _finite_arr(dj_real_away)
            real_anti_rate = float(np.mean(real_away_arr < 0.0)) if real_away_arr.size else float("nan")

            rows.append(
                {
                    "task": task,
                    "size": size,
                    "view": view,
                    "radius_m": r,
                    "radius_cm": round(r * 100.0, 2),
                    "n_setups": n_valid,
                    "anti_goal_contraction_count": anti_goal_count,
                    "anti_goal_contraction_rate": anti_goal_rate,
                    "foreign_contraction_rate": _safe_stat(dj_pred_for_dir_neg, np.mean),
                    "foreign_away_contraction_rate": _safe_stat(
                        [1.0 if v < 0.0 else 0.0 for v in dj_pred_for_away], np.mean
                    ),
                    "mean_dJ_pred_toward": _safe_stat(dj_pred_toward, np.mean),
                    "median_dJ_pred_toward": _safe_stat(dj_pred_toward, np.median),
                    "std_dJ_pred_toward": _safe_stat(dj_pred_toward, np.std),
                    "mean_dJ_pred_away": _safe_stat(dj_pred_away, np.mean),
                    "median_dJ_pred_away": _safe_stat(dj_pred_away, np.median),
                    "std_dJ_pred_away": _safe_stat(dj_pred_away, np.std),
                    "mean_dJ_pred_orth": _safe_stat(dj_pred_orth, np.mean),
                    "median_dJ_pred_orth": _safe_stat(dj_pred_orth, np.median),
                    "mean_dJ_pred_foreign": _safe_stat(dj_pred_for_all, np.mean),
                    "median_dJ_pred_foreign": _safe_stat(dj_pred_for_all, np.median),
                    "discriminability_mean": _safe_stat(disc_pred, np.mean),
                    "discriminability_median": _safe_stat(disc_pred, np.median),
                    "frac_toward_beats_away": _safe_stat(toward_beats_away_pred, np.mean),
                    "n_realized": len(dj_real_away),
                    "real_anti_goal_contraction_rate": real_anti_rate,
                    "mean_dJ_real_toward": _safe_stat(dj_real_toward, np.mean),
                    "median_dJ_real_toward": _safe_stat(dj_real_toward, np.median),
                    "mean_dJ_real_away": _safe_stat(dj_real_away, np.mean),
                    "median_dJ_real_away": _safe_stat(dj_real_away, np.median),
                    "mean_dJ_real_orth": _safe_stat(dj_real_orth, np.mean),
                    "median_dJ_real_orth": _safe_stat(dj_real_orth, np.median),
                    "mean_dJ_real_foreign_away": _safe_stat(dj_real_for_away, np.mean),
                    "real_discriminability_mean": _safe_stat(disc_real, np.mean),
                    "real_frac_toward_beats_away": _safe_stat(toward_beats_away_real, np.mean),
                    "mean_delta_d_phys_toward_cm": _safe_stat(d_phys_toward_cm, np.mean),
                    "mean_delta_d_phys_away_cm": _safe_stat(d_phys_away_cm, np.mean),
                    "mean_delta_d_phys_orth_cm": _safe_stat(d_phys_orth_cm, np.mean),
                    "object_fell_rate_toward": _safe_stat(fell_toward, np.mean),
                    "object_fell_rate_away": _safe_stat(fell_away, np.mean),
                }
            )
    return rows


def write_summary_csv(rows: Sequence[dict[str, Any]], out_csv: str | Path) -> None:
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean = {}
            for k in fieldnames:
                v = row[k]
                if isinstance(v, float) and not math.isfinite(v):
                    clean[k] = ""
                else:
                    clean[k] = v
            writer.writerow(clean)


# ── Publication Multi-Panel Figure (Offline-Capable) ────────────────────────────────────────────────────


def plot_h1_wrist_probe(
    results: Sequence[dict[str, Any]],
    out_png: str | Path,
    out_pdf: str | Path | None = None,
) -> None:
    """Render a multi-panel diagnostic figure answering Instructor Point 3.

    One row per (task, size) dataset, three columns:
      Col 0: Mean predicted Delta J(u) by direction (toward, away, orth, foreign)
             for View 0 (side), View 1 (wrist), and Dual (0.5/0.5).
      Col 1: Anti-goal contraction rate P(Delta J(away) < 0) across radii
             (solid = WM predicted, dashed = simulator-realized ViT-G when present).
      Col 2: Directional discriminability Delta J(away) - Delta J(toward) (> 0 = correct)
             annotated with P(toward < away) at r = 10 cm (clipping boundary).
    """
    if not results:
        raise ValueError("No probe result JSON records provided for plotting")

    out_png_p = Path(out_png)
    out_png_p.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
        }
    )

    n_rows = len(results)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(16.6, 4.35 * n_rows + 0.9),
        facecolor=CARD_BG,
        squeeze=False,
    )

    for row_idx, res in enumerate(results):
        rows = res.get("summary") or summarize_h1_wrist_results(res)
        by_vr = {(r["view"], float(r["radius_m"])): r for r in rows}
        radii_m = sorted({float(r["radius_m"]) for r in rows})
        radii_cm = [r * 100.0 for r in radii_m]

        task_lbl = {"reach": "Reach", "objreach": "ObjectReach"}.get(res["task"], str(res["task"]))
        size_lbl = f"wm-{res['size']}"
        n_setups = len(res.get("setups", []))

        ax0, ax1, ax2 = axes[row_idx]
        for ax in (ax0, ax1, ax2):
            _style_ax(ax)
            ax.axvline(10.0, color="#64748B", lw=1.1, ls=":", alpha=0.85)

        # ── Col 0: Delta J_pred (away vs toward vs foreign) per view ──
        for v in VIEWS:
            col = VIEW_COLORS[v]
            away_y = [by_vr[(v, r)]["mean_dJ_pred_away"] for r in radii_m]
            tow_y = [by_vr[(v, r)]["mean_dJ_pred_toward"] for r in radii_m]
            for_y = [by_vr[(v, r)]["mean_dJ_pred_foreign"] for r in radii_m]
            ax0.plot(radii_cm, away_y, color=col, lw=2.2, marker="o", ms=5, label=f"{VIEW_LABELS[v]}: away")
            ax0.plot(radii_cm, tow_y, color=col, lw=1.5, ls="--", marker="^", ms=4.5, alpha=0.82, label=f"{VIEW_LABELS[v]}: toward")
            if v == "view1":
                ax0.plot(radii_cm, for_y, color=col, lw=1.4, ls=":", marker="x", ms=5, alpha=0.85, label="View 1: foreign goal")
        ax0.axhline(0.0, color=INK_DARK, lw=1.0, ls="-", alpha=0.6)
        ymin, ymax = ax0.get_ylim()
        if ymin < 0:
            ax0.axhspan(ymin, 0.0, color="#FEE2E2", alpha=0.25, zorder=0)
        ax0.set_xlim(min(radii_cm) - 0.8, max(radii_cm) + 1.0)
        ax0.set_xlabel("Probe radius r (cm)  [dotted = ±10 cm clip]")
        ax0.set_ylabel("Mean ΔJ_pred vs u=0  (< 0 drops)")
        ax0.set_title(f"{task_lbl} · {size_lbl} (n={n_setups}): Predicted ΔJ by Direction", color=INK_DARK)
        if row_idx == 0:
            ax0.legend(fontsize=7.3, ncol=2, loc="best", frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)

        # ── Col 1: Anti-Goal Contraction Rate P(Delta J(away) < 0) ──
        has_real = any(by_vr[("dual", r)]["n_realized"] > 0 for r in radii_m)
        for v in VIEWS:
            col = VIEW_COLORS[v]
            pred_rate = [100.0 * by_vr[(v, r)]["anti_goal_contraction_rate"] for r in radii_m]
            ax1.plot(radii_cm, pred_rate, color=col, lw=2.3, marker="o", ms=5.5, label=f"{VIEW_LABELS[v]} (WM pred)")
            if has_real:
                real_rate = [100.0 * by_vr[(v, r)]["real_anti_goal_contraction_rate"] for r in radii_m]
                if any(math.isfinite(val) for val in real_rate):
                    ax1.plot(
                        radii_cm,
                        real_rate,
                        color=col,
                        lw=1.6,
                        ls="--",
                        marker="s",
                        ms=4.5,
                        alpha=0.75,
                        label=f"{VIEW_LABELS[v]} (Sim real)",
                    )
        ax1.set_ylim(-4, 106)
        ax1.set_xlim(min(radii_cm) - 0.8, max(radii_cm) + 1.0)
        ax1.set_xlabel("Probe radius r (cm)  [dotted = ±10 cm clip]")
        ax1.set_ylabel("Anti-goal contraction rate (%)")
        ax1.set_title(f"{task_lbl} · {size_lbl}: P(ΔJ(away) < 0)", color=INK_DARK)
        if row_idx == 0:
            ax1.legend(fontsize=7.4, ncol=1 if not has_real else 2, loc="best", frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)

        # ── Col 2: Directional Discriminability Delta J(away) - Delta J(toward) ──
        for v in VIEWS:
            col = VIEW_COLORS[v]
            disc_y = [by_vr[(v, r)]["discriminability_mean"] for r in radii_m]
            ax2.plot(radii_cm, disc_y, color=col, lw=2.3, marker="o", ms=5.5, label=f"{VIEW_LABELS[v]} (WM pred)")
            if has_real:
                rdisc_y = [by_vr[(v, r)]["real_discriminability_mean"] for r in radii_m]
                if any(math.isfinite(val) for val in rdisc_y):
                    ax2.plot(
                        radii_cm,
                        rdisc_y,
                        color=col,
                        lw=1.5,
                        ls="--",
                        marker="s",
                        ms=4.5,
                        alpha=0.75,
                        label=f"{VIEW_LABELS[v]} (Sim real)",
                    )
        ax2.axhline(0.0, color=INK_DARK, lw=1.0, ls="-", alpha=0.65)
        r10 = min(radii_m, key=lambda x: abs(x - 0.10))
        note_parts = [
            f"{v}:{100.0 * by_vr[(v, r10)]['frac_toward_beats_away']:.0f}%"
            for v in VIEWS
        ]
        ax2.text(
            0.5,
            1.015,
            f"P(toward < away) @ {r10 * 100:.0f}cm — " + " · ".join(note_parts),
            transform=ax2.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.8,
            family="DejaVu Sans Mono",
            color=INK_MUTED,
        )
        ax2.set_xlim(min(radii_cm) - 0.8, max(radii_cm) + 1.0)
        ax2.set_xlabel("Probe radius r (cm)  [dotted = ±10 cm clip]")
        ax2.set_ylabel("ΔJ(away) − ΔJ(toward)  (> 0 correct)")
        ax2.set_title(f"{task_lbl} · {size_lbl}: Directional Discriminability", color=INK_DARK, pad=18)
        if row_idx == 0:
            ax2.legend(fontsize=7.4, loc="best", frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)

    fig.suptitle(
        "H=1 Wrist-Camera Diagnostic: Does Moving Away from the Goal Lower Latent Cost? (action_repeat=2)",
        fontsize=13.0,
        fontweight="bold",
        color=INK_DARK,
        y=0.992,
    )
    fig.tight_layout(rect=[0.005, 0.01, 0.995, 0.965])
    fig.savefig(out_png_p, dpi=220, facecolor=CARD_BG, bbox_inches="tight")
    if out_pdf is not None:
        fig.savefig(out_pdf, facecolor=CARD_BG, bbox_inches="tight")
    plt.close(fig)


# ── Pod Runtime Helpers (Lazy Torch / RoboCasa Imports) ─────────────────────────────────────────────────


def _patch_gqa_sdpa_fp32_safe() -> None:
    """Extend SDPA GQA expansion to fp32 on Ampere+ as well as pre-Ampere (mirrors run_client.py)."""
    import torch
    import torch.nn.functional as _F

    if not torch.cuda.is_available():
        return
    pre_ampere = torch.cuda.get_device_capability()[0] < 8
    orig_sdpa = _F.scaled_dot_product_attention
    if getattr(orig_sdpa, "_gqa_fp32_safe_patched", False):
        return

    def _sdpa_gqa_safe(q, k, v, *args, enable_gqa=False, **kwargs):
        if enable_gqa and q.shape[1] != k.shape[1] and (pre_ampere or q.dtype == torch.float32):
            groups = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
            enable_gqa = False
        return orig_sdpa(q, k, v, *args, enable_gqa=enable_gqa, **kwargs)

    _sdpa_gqa_safe._gqa_fp32_safe_patched = True  # type: ignore[attr-defined]
    _F.scaled_dot_product_attention = _sdpa_gqa_safe


def _precision_context(precision: str, device: str):
    import torch

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return contextlib.nullcontext()
    if precision == "fp32":
        return torch.autocast("cuda", enabled=False)
    if precision == "fp16":
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)
    if precision == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
    raise ValueError(f"Unsupported precision: {precision!r}")


def _resolve_precision(precision_arg: str, size: str) -> str:
    if precision_arg != "auto":
        return precision_arg
    return "fp16" if size in ("1b", "2b", "4b", "8b") else "fp32"


def _extract_env_distance(task: str, info: dict[str, Any], ee_base: np.ndarray, goal_ee_base: np.ndarray) -> tuple[float, str]:
    """Match RoboCasa's exact reward distance metric (object distance on ObjectReach, EE on Reach)."""
    if task == "objreach":
        if "object_reach_distance_to_goal" in info and math.isfinite(float(info["object_reach_distance_to_goal"])):
            return float(info["object_reach_distance_to_goal"]), "object_reach_distance_to_goal"
    if "reach_distance_to_goal" in info and math.isfinite(float(info["reach_distance_to_goal"])):
        return float(info["reach_distance_to_goal"]), "reach_distance_to_goal"
    return float(np.linalg.norm(ee_base - goal_ee_base)), "ee_base_l2_fallback"


def _extract_env_d0(task: str, info: dict[str, Any]) -> float:
    key = "object_reach_d0" if task == "objreach" else "reach_d0"
    val = info.get(key, float("nan"))
    try:
        fval = float(val)
        return fval if math.isfinite(fval) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _snapshot_sim_state(env) -> dict[str, Any] | None:
    """Capture complete MuJoCo + RoboCasa wrapper state right after init reset."""
    inner = getattr(env, "_env", env)
    rs_env = getattr(inner, "_env", None)
    sim = getattr(rs_env, "sim", None)
    if sim is None or not hasattr(sim, "get_state"):
        return None
    snap: dict[str, Any] = {
        "mj_state": sim.get_state(),
        "ctrl": np.array(sim.data.ctrl, dtype=np.float64, copy=True),
        "qacc_warmstart": np.array(sim.data.qacc_warmstart, dtype=np.float64, copy=True)
        if hasattr(sim.data, "qacc_warmstart")
        else None,
        "base_joint_qpos": np.array(inner._base_joint_qpos, dtype=np.float64, copy=True)
        if getattr(inner, "_base_joint_qpos", None) is not None
        else None,
        "gripper_target": getattr(env, "_gripper_target", None),
        "rs_timestep": getattr(rs_env, "timestep", None),
        "rs_done": getattr(rs_env, "done", None),
        "rs_cur_time": getattr(rs_env, "cur_time", None),
    }
    return snap


def _restore_sim_state(env, snap: dict[str, Any]) -> None:
    """Restore MuJoCo + RoboCasa wrapper state in ~2 ms instead of rebuilding kitchen XML."""
    inner = getattr(env, "_env", env)
    rs_env = getattr(inner, "_env", None)
    sim = rs_env.sim
    sim.set_state(snap["mj_state"])
    sim.data.ctrl[:] = snap["ctrl"]
    if snap.get("qacc_warmstart") is not None and hasattr(sim.data, "qacc_warmstart"):
        sim.data.qacc_warmstart[:] = snap["qacc_warmstart"]
    sim.forward()
    if snap.get("base_joint_qpos") is not None:
        inner._base_joint_qpos = snap["base_joint_qpos"].copy()
    if snap.get("gripper_target") is not None and hasattr(env, "_gripper_target"):
        env._gripper_target = snap["gripper_target"]
    if snap.get("rs_timestep") is not None and hasattr(rs_env, "timestep"):
        rs_env.timestep = snap["rs_timestep"]
    if snap.get("rs_done") is not None and hasattr(rs_env, "done"):
        rs_env.done = snap["rs_done"]
    if snap.get("rs_cur_time") is not None and hasattr(rs_env, "cur_time"):
        rs_env.cur_time = snap["rs_cur_time"]
    for rob in getattr(rs_env, "robots", []):
        cc = getattr(rob, "composite_controller", None)
        if cc is not None and hasattr(cc, "reset"):
            try:
                cc.reset()
            except Exception:
                pass


def collect_h1_snapshots(
    task: str,
    setups: Sequence[dict[str, Any]],
    radii: Sequence[float],
    paper: bool = True,
    skip_sim_real: bool = False,
    fast_reset: bool = True,
) -> dict[str, Any]:
    """Collect resettable RoboCasa snapshots once per task for bit-identical 300M/1B evaluation."""
    from action_components import split_7d_action

    def _step_delta(env, xyz_base: np.ndarray):
        a7 = np.array([xyz_base[0], xyz_base[1], xyz_base[2], 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return env.step(split_7d_action(a7))

    # Group by (scene, object) so each RoboCasa kitchen env is instantiated once per group
    groups: dict[tuple[int, str], list[tuple[int, dict[str, Any]]]] = {}
    group_order: list[tuple[int, str]] = []
    for idx, setup in enumerate(setups):
        obj = setup.get("object") or "banana"
        key = (int(setup["scene"]), obj)
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append((idx, setup))

    records_by_idx: dict[int, dict[str, Any]] = {}
    aux_foreign_goal_images: dict[str, np.ndarray] | None = None
    fast_reset_verified: bool | None = None if fast_reset else False

    for scene, obj in group_order:
        print(f"[h1_wrist] Initializing RoboCasa env: task={task} scene={scene} object={obj} paper={paper} ...")
        env = create_inprocess_env(task, scene=scene, paper=paper, object_name=obj)
        try:
            for orig_idx, setup in groups[(scene, obj)]:
                seed = int(setup["seed"])
                print(f"[h1_wrist] Collecting snapshot [{orig_idx + 1}/{len(setups)}] task={task} scene={scene} seed={seed} obj={obj} ...")
                try:
                    goal_obs, goal_info = env.reset(**_reset_kwargs(task, "goal", seed, scene, paper, object_name=obj))
                    init_obs, init_info = env.reset(**_reset_kwargs(task, "init", seed, scene, paper, object_name=obj))
                except RuntimeError as exc:
                    print(f"[h1_wrist] Skipping scene={scene} seed={seed} (reset failed: {exc})", file=sys.stderr)
                    continue

                start_ee_base = np.asarray(init_obs["proprio_robocasa"][7:10], dtype=np.float64)
                goal_ee_base = np.asarray(goal_obs["proprio_robocasa"][7:10], dtype=np.float64)
                delta_ee_base = goal_ee_base - start_ee_base
                d0_ee_m = float(np.linalg.norm(delta_ee_base))
                if d0_ee_m < 1e-9:
                    print(f"[h1_wrist] Skipping scene={scene} seed={seed} (degenerate delta_p={d0_ee_m})", file=sys.stderr)
                    continue

                actions, specs, frame = build_probe_actions(delta_ee_base, radii)
                d0_info_m = _extract_env_d0(task, init_info or {})

                sim_real: dict[str, Any] = {}
                if not skip_sim_real:
                    init_snap = _snapshot_sim_state(env) if fast_reset else None
                    # Execute u = 0 baseline so realized Delta J_real and Delta d_phys share the exact same step path
                    obs_z, rew_z, _, info_z = _step_delta(env, np.zeros(3, dtype=np.float32))
                    ee_z = np.asarray(obs_z["proprio_robocasa"][7:10], dtype=np.float64)
                    dist_z, dist_src = _extract_env_distance(task, info_z or {}, ee_z, goal_ee_base)
                    if not math.isfinite(d0_info_m):
                        d0_info_m = _extract_env_d0(task, info_z or {})
                    sim_real["zero"] = {
                        "images": _extract_images(obs_z),
                        "ee_base": ee_z.tolist(),
                        "dist_m": dist_z,
                        "dist_source": dist_src,
                        "d_ee_m": float(np.linalg.norm(ee_z - goal_ee_base)),
                        "reward": float(rew_z),
                        "object_fell": bool((info_z or {}).get("object_reach_object_fell", False)),
                        "blocking_residual_m": float((info_z or {}).get("blocking_residual_m", float("nan"))),
                    }

                    by_rk = {(sp["radius_m"], sp["kind"]): sp["index"] for sp in specs if sp["kind"] != "zero"}
                    sim_real["radii"] = {}
                    for r in radii:
                        r_key = f"{float(r):.4f}"
                        sim_real["radii"][r_key] = {}
                        for kind in REAL_SIM_DIRECTIONS:
                            act_vec = actions[by_rk[(float(r), kind)]]
                            if fast_reset_verified is True and init_snap is not None:
                                _restore_sim_state(env, init_snap)
                                obs_p, rew_p, _, info_p = _step_delta(env, act_vec)
                            elif fast_reset_verified is None and init_snap is not None:
                                # Self-verify fast state-restore vs full env.reset() on the first probe
                                _restore_sim_state(env, init_snap)
                                obs_f, rew_f, _, info_f = _step_delta(env, act_vec)
                                ee_f = np.asarray(obs_f["proprio_robocasa"][7:10], dtype=np.float64)
                                dist_f, _ = _extract_env_distance(task, info_f or {}, ee_f, goal_ee_base)
                                imgs_f = _extract_images(obs_f)

                                env.reset(**_reset_kwargs(task, "init", seed, scene, paper, object_name=obj))
                                obs_p, rew_p, _, info_p = _step_delta(env, act_vec)
                                ee_p_chk = np.asarray(obs_p["proprio_robocasa"][7:10], dtype=np.float64)
                                dist_p_chk, _ = _extract_env_distance(task, info_p or {}, ee_p_chk, goal_ee_base)
                                imgs_p = _extract_images(obs_p)

                                max_img_diff = max(
                                    int(np.max(np.abs(imgs_f[k].astype(np.int16) - imgs_p[k].astype(np.int16))))
                                    for k in imgs_p
                                )
                                dist_diff = abs(dist_f - dist_p_chk)
                                ee_diff = float(np.linalg.norm(ee_f - ee_p_chk))
                                if max_img_diff <= 2 and dist_diff <= 1e-3 and ee_diff <= 1e-3:
                                    fast_reset_verified = True
                                    print(
                                        f"[h1_wrist] fast-reset parity VERIFIED on {task} "
                                        f"(max_img_diff={max_img_diff}, dist_diff={dist_diff:.2e}, ee_diff={ee_diff:.2e})"
                                    )
                                else:
                                    fast_reset_verified = False
                                    print(
                                        f"[h1_wrist] fast-reset parity MISMATCH on {task} "
                                        f"(max_img_diff={max_img_diff}, dist_diff={dist_diff:.2e}, ee_diff={ee_diff:.2e}); "
                                        f"falling back to full env.reset()",
                                        file=sys.stderr,
                                    )
                            else:
                                env.reset(**_reset_kwargs(task, "init", seed, scene, paper, object_name=obj))
                                obs_p, rew_p, _, info_p = _step_delta(env, act_vec)
                            ee_p = np.asarray(obs_p["proprio_robocasa"][7:10], dtype=np.float64)
                            dist_p, dist_src_p = _extract_env_distance(task, info_p or {}, ee_p, goal_ee_base)
                            sim_real["radii"][r_key][kind] = {
                                "images": _extract_images(obs_p),
                                "ee_base": ee_p.tolist(),
                                "dist_m": dist_p,
                                "dist_source": dist_src_p,
                                "delta_d_phys_m": float(dist_p - dist_z),
                                "d_ee_m": float(np.linalg.norm(ee_p - goal_ee_base)),
                                "delta_d_ee_m": float(np.linalg.norm(ee_p - goal_ee_base) - sim_real["zero"]["d_ee_m"]),
                                "reward": float(rew_p),
                                "object_fell": bool((info_p or {}).get("object_reach_object_fell", False)),
                                "blocking_residual_m": float((info_p or {}).get("blocking_residual_m", float("nan"))),
                            }

                records_by_idx[orig_idx] = {
                    "scene": scene,
                    "seed": seed,
                    "object": setup.get("object"),
                    "goal_images": _extract_images(goal_obs),
                    "init_images": _extract_images(init_obs),
                    "init_pose": np.asarray(init_obs["pose"], dtype=np.float32),
                    "init_proprio_robocasa": np.asarray(init_obs["proprio_robocasa"], dtype=np.float32),
                    "start_ee_base": start_ee_base.tolist(),
                    "goal_ee_base": goal_ee_base.tolist(),
                    "delta_ee_base": delta_ee_base.tolist(),
                    "d0_ee_m": d0_ee_m,
                    "d0_env_m": d0_info_m,
                    "d_goal_unit": frame["d_goal"].tolist(),
                    "d_orth1_unit": frame["d_orth1"].tolist(),
                    "d_orth2_unit": frame["d_orth2"].tolist(),
                    "actions": actions,
                    "specs": specs,
                    "sim_real": sim_real,
                }

            if len(setups) == 1 and aux_foreign_goal_images is None:
                aux_seed = int(setups[0]["seed"]) + 101
                try:
                    fg_obs, _ = env.reset(**_reset_kwargs(task, "goal", aux_seed, scene, paper, object_name=obj))
                    aux_foreign_goal_images = _extract_images(fg_obs)
                except RuntimeError as exc:
                    print(f"[h1_wrist] Warning: aux foreign seed {aux_seed} failed: {exc}", file=sys.stderr)
        finally:
            try:
                env.close()
            except Exception:
                pass

    ordered = [records_by_idx[i] for i in sorted(records_by_idx)]
    return {
        "task": task,
        "paper": bool(paper),
        "radii_m": [float(r) for r in radii],
        "skip_sim_real": bool(skip_sim_real),
        "setups": ordered,
        "aux_foreign_goal_images": aux_foreign_goal_images,
    }


def _batch_view_l1(pred_f, goal_f) -> dict[str, np.ndarray]:
    """pred_f: [N, V, D], goal_f: [1, V, D] -> dict(dual, view0, view1) each [N]."""
    per_v = (pred_f.float().to(goal_f.device) - goal_f.float()).abs().mean(-1).cpu().numpy()  # [N, V]
    v0 = per_v[:, 0]
    v1 = per_v[:, 1] if per_v.shape[1] > 1 else v0
    return {"dual": 0.5 * (v0 + v1), "view0": v0, "view1": v1}


def _run_features_oom_safe(prob, actions_t, precision: str, device: str, initial_chunk: int):
    """Run H=1 prob.features with explicit CUDA OOM handling (halve chunk down to 1, never fabricate)."""
    import torch

    chunk = max(1, int(initial_chunk))
    while True:
        prev_chunk = os.environ.get("PLAN_CHUNK")
        os.environ["PLAN_CHUNK"] = str(chunk)
        try:
            with torch.no_grad(), _precision_context(precision, device):
                return prob.features(actions_t, count=False)
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if chunk <= 1:
                raise RuntimeError(f"CUDA OOM even at PLAN_CHUNK=1 (precision={precision}): {exc}") from exc
            next_chunk = max(1, chunk // 2)
            print(
                f"[h1_wrist] CUDA OOM at PLAN_CHUNK={chunk} (precision={precision}); retrying with PLAN_CHUNK={next_chunk}",
                file=sys.stderr,
            )
            chunk = next_chunk
        finally:
            if prev_chunk is None:
                os.environ.pop("PLAN_CHUNK", None)
            else:
                os.environ["PLAN_CHUNK"] = prev_chunk


def evaluate_model_on_snapshots(
    wm,
    planners_core,
    snapshots: dict[str, Any],
    size: str,
    checkpoint_path: str,
    device: str,
    precision: str,
    chunk_size: int,
) -> dict[str, Any]:
    """Evaluate one predictor (300M / 1B) on cached H=1 task snapshots (action_repeat=2, use_cache=True)."""
    import torch

    task = snapshots["task"]
    radii_m = [float(r) for r in snapshots["radii_m"]]
    snaps = snapshots["setups"]
    if not snaps:
        raise RuntimeError(f"No valid simulator snapshots available for task={task}")

    t0 = time.time()
    encoded_init = [_encode_images_dict(wm, s["init_images"], device) for s in snaps]
    encoded_goal = [_encode_images_dict(wm, s["goal_images"], device) for s in snaps]
    aux_foreign = (
        _encode_images_dict(wm, snapshots["aux_foreign_goal_images"], device)
        if snapshots.get("aux_foreign_goal_images") is not None
        else None
    )

    foreign_indices = select_foreign_indices(snaps)
    setup_results: list[dict[str, Any]] = []

    for i, snap in enumerate(snaps):
        obs_feat = encoded_init[i]
        real_goal_feat = encoded_goal[i]
        f_idx = foreign_indices[i]
        if f_idx is not None:
            for_goal_feat = encoded_goal[f_idx]
            foreign_meta = {
                "scene": snaps[f_idx]["scene"],
                "seed": snaps[f_idx]["seed"],
                "object": snaps[f_idx]["object"],
                "same_kitchen": bool(snaps[f_idx]["scene"] == snap["scene"]),
            }
        elif aux_foreign is not None:
            for_goal_feat = aux_foreign
            foreign_meta = {"scene": snap["scene"], "seed": snap["seed"] + 101, "object": snap["object"], "same_kitchen": True}
        else:
            raise RuntimeError("Cannot select foreign goal: only 1 setup and no auxiliary foreign goal available")

        obs_meta = {
            "pose": snap["init_pose"],
            "proprio_robocasa": snap["init_proprio_robocasa"],
        }
        # Exact H=1 planning path: embodiment_id=2, action_repeat=2, use_cache=True
        wm_state = _build_wm_state(wm, obs_feat, obs_meta, embodiment_id=2, device=device)
        prob = planners_core.Problem(
            wm_state,
            real_goal_feat,
            [0.5, 0.5],
            wm.step,
            device,
            use_cache=True,
            maxnorm=0.30,
            repeat=2,
            embodiment=2,
        )

        actions_t = torch.from_numpy(np.asarray(snap["actions"], dtype=np.float32))[:, None, :].to(device)  # [N, 1, 3]
        pred_f = _run_features_oom_safe(prob, actions_t, precision=precision, device=device, initial_chunk=chunk_size)

        goal_real_flat = real_goal_feat.flatten(3, 5)[:, 0].float().to(device)
        goal_for_flat = for_goal_feat.flatten(3, 5)[:, 0].float().to(device)
        init_flat = obs_feat.flatten(3, 5)[:, 0].float().to(device)

        j_init_real = {v: float(arr[0]) for v, arr in _batch_view_l1(init_flat, goal_real_flat).items()}
        j_pred_real = _batch_view_l1(pred_f, goal_real_flat)
        j_pred_for = _batch_view_l1(pred_f, goal_for_flat)

        j0_pred_real = {v: float(j_pred_real[v][0]) for v in VIEWS}
        j0_pred_for = {v: float(j_pred_for[v][0]) for v in VIEWS}

        specs = snap["specs"]
        pred_by_radius: dict[str, Any] = {}
        for r in radii_m:
            r_key = f"{r:.4f}"
            pred_by_radius[r_key] = {
                "radius_m": r,
                "real_goal": {v: {} for v in VIEWS},
                "foreign_goal": {v: {} for v in VIEWS},
            }
        for sp in specs:
            if sp["kind"] == "zero":
                continue
            r_key = f"{float(sp['radius_m']):.4f}"
            idx = int(sp["index"])
            kind = sp["kind"]
            for v in VIEWS:
                pred_by_radius[r_key]["real_goal"][v][kind] = float(j_pred_real[v][idx] - j0_pred_real[v])
                pred_by_radius[r_key]["foreign_goal"][v][kind] = float(j_pred_for[v][idx] - j0_pred_for[v])

        # Simulator-realized encoding & physical progress
        realized_out: dict[str, Any] = {}
        j0_real_real: dict[str, float] | None = None
        j0_real_for: dict[str, float] | None = None
        sim_real = snap.get("sim_real") or {}
        if sim_real and "zero" in sim_real:
            f_z = _encode_images_dict(wm, sim_real["zero"]["images"], device).flatten(3, 5)[:, 0].to(device)
            j0_real_real = {v: float(arr[0]) for v, arr in _batch_view_l1(f_z, goal_real_flat).items()}
            j0_real_for = {v: float(arr[0]) for v, arr in _batch_view_l1(f_z, goal_for_flat).items()}
            for r in radii_m:
                r_key = f"{r:.4f}"
                r_sim = sim_real["radii"].get(r_key, {})
                real_entry: dict[str, Any] = {
                    "radius_m": r,
                    "real_goal": {v: {} for v in VIEWS},
                    "foreign_goal": {v: {} for v in VIEWS},
                    "physical": {},
                }
                for kind in REAL_SIM_DIRECTIONS:
                    if kind not in r_sim:
                        continue
                    item = r_sim[kind]
                    f_p = _encode_images_dict(wm, item["images"], device).flatten(3, 5)[:, 0].to(device)
                    jr_real = _batch_view_l1(f_p, goal_real_flat)
                    jr_for = _batch_view_l1(f_p, goal_for_flat)
                    for v in VIEWS:
                        real_entry["real_goal"][v][kind] = float(jr_real[v][0] - j0_real_real[v])
                        real_entry["foreign_goal"][v][kind] = float(jr_for[v][0] - j0_real_for[v])
                    real_entry["physical"][kind] = {
                        "dist_m": float(item["dist_m"]),
                        "delta_d_phys_m": float(item["delta_d_phys_m"]),
                        "dist_source": item["dist_source"],
                        "d_ee_m": float(item["d_ee_m"]),
                        "delta_d_ee_m": float(item["delta_d_ee_m"]),
                        "reward": float(item["reward"]),
                        "object_fell": bool(item["object_fell"]),
                        "blocking_residual_m": float(item["blocking_residual_m"]),
                    }
                realized_out[r_key] = real_entry

        setup_results.append(
            {
                "scene": snap["scene"],
                "seed": snap["seed"],
                "object": snap["object"],
                "d0_ee_m": snap["d0_ee_m"],
                "d0_env_m": snap["d0_env_m"],
                "start_ee_base": snap["start_ee_base"],
                "goal_ee_base": snap["goal_ee_base"],
                "d_goal_unit": snap["d_goal_unit"],
                "foreign_source": foreign_meta,
                "J_init_real_goal": j_init_real,
                "J_pred_zero_real_goal": j0_pred_real,
                "J_pred_zero_foreign_goal": j0_pred_for,
                "J_real_zero_real_goal": j0_real_real,
                "J_real_zero_foreign_goal": j0_real_for,
                "predicted": pred_by_radius,
                "realized": realized_out,
            }
        )

    result: dict[str, Any] = {
        "task": task,
        "size": size,
        "checkpoint": checkpoint_path,
        "paper": bool(snapshots["paper"]),
        "embodiment_id": 2,
        "action_repeat": 2,
        "use_cache": True,
        "precision": precision,
        "radii_m": radii_m,
        "skip_sim_real": bool(snapshots["skip_sim_real"]),
        "elapsed_s": round(time.time() - t0, 2),
        "setups": setup_results,
    }
    result["summary"] = summarize_h1_wrist_results(result)
    return result


# ── CLI ──────────────────────────────────────────────────────────────────────────────────────────────────


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="H=1 wrist-camera goal-free contraction & directional sensitivity probe (300M & 1B)."
    )
    p.add_argument("--repo", default=os.environ.get("REPO", ""), help="Path to robo_jepa clone (env: REPO)")
    p.add_argument("--models", default=os.environ.get("MODELS", ""), help="Checkpoint directory holding wm-<size>/ (env: MODELS)")
    p.add_argument("--tasks", default="reach,objreach", help="Comma-separated tasks (reach,objreach)")
    p.add_argument("--sizes", default="300m,1b", help="Comma-separated predictor sizes (e.g. 300m,1b)")
    p.add_argument("--step", default=None, help="Optional checkpoint step override (default: canonical per size)")
    p.add_argument("--n-setups", type=int, default=20, help="Number of setups per task (default: 20)")
    p.add_argument(
        "--selection",
        choices=("prefix", "stratified"),
        default="prefix",
        help="Setup slicing mode from setups/<task>.txt (default: prefix = exact first n setups)",
    )
    p.add_argument(
        "--radii",
        default="0.02,0.05,0.10,0.15,0.20,0.30",
        help="Comma-separated probe radii in meters",
    )
    p.add_argument(
        "--skip-sim-real",
        action="store_true",
        default=False,
        help="Skip executing probe actions in RoboCasa (default: False, runs both predicted & realized)",
    )
    p.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    p.add_argument("--chunk-size", type=int, default=0, help="World-model rollout chunk size (0 = auto)")
    p.add_argument("--paper", type=int, default=1, help="1 for Table-14 paper env settings (default: 1)")
    p.add_argument("--device", default=os.environ.get("DEVICE", "cuda"), help="Torch device (default: cuda)")
    p.add_argument("--snapshot-cache-dir", default="", help="Directory to cache per-task simulator snapshots")
    p.add_argument("--out-dir", default="outputs/h1_wrist_probe", help="Output directory")
    p.add_argument("--collect-only", action="store_true", default=False, help="Collect & cache RoboCasa snapshots on CPU then exit without loading WorldModel")
    p.add_argument("--fast-reset", type=int, default=1, choices=(0, 1), help="Self-verified MuJoCo state-restore between probes of the same setup (default: 1)")
    p.add_argument("--shard", default="", help="Optional shard k/N (0-indexed) for parallel --collect-only")
    p.add_argument("--plot-only", nargs="+", default=None, help="Offline mode: re-summarize & plot existing JSON files")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        loaded: list[dict[str, Any]] = []
        all_rows: list[dict[str, Any]] = []
        for jp in args.plot_only:
            with open(jp, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            data["summary"] = summarize_h1_wrist_results(data)
            loaded.append(data)
            all_rows.extend(data["summary"])
        write_summary_csv(all_rows, out_dir / "h1_wrist_probe_summary.csv")
        plot_h1_wrist_probe(
            loaded,
            out_png=out_dir / "h1_wrist_probe.png",
            out_pdf=out_dir / "h1_wrist_probe.pdf",
        )
        print(f"[h1_wrist] Offline summary & figure written to {out_dir}")
        return loaded

    if not args.repo or not args.models:
        raise SystemExit("Set --repo and --models (or REPO / MODELS env vars) to run live probes.")

    _setup_pod_paths(args.repo)
    import torch

    if os.environ.get("DETERMINISTIC", "1") == "1":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    _patch_offline_torch_hub()
    _patch_gqa_sdpa_fp32_safe()

    from app.robo_jepa.world_model import WorldModel
    from planners import core as planners_core

    tasks = parse_csv_tokens(args.tasks)
    sizes = parse_csv_tokens(args.sizes)
    radii = [float(x) for x in parse_csv_tokens(args.radii)]
    cache_dir = Path(args.snapshot_cache_dir) if args.snapshot_cache_dir else out_dir

    shard_k: int | None = None
    shard_n: int | None = None
    if getattr(args, "shard", ""):
        parts = str(args.shard).split("/")
        if len(parts) != 2:
            raise ValueError(f"--shard must be k/N, got {args.shard!r}")
        shard_k, shard_n = int(parts[0]), int(parts[1])
        if not (0 <= shard_k < shard_n):
            raise ValueError(f"Invalid --shard {args.shard!r}")

    # Step 1: Collect or load cached RoboCasa snapshots per task (shared identically across 300M & 1B)
    task_snapshots: dict[str, dict[str, Any]] = {}
    for task in tasks:
        if task not in ("reach", "objreach"):
            raise ValueError(f"probe_h1_wrist.py supports H=1 tasks reach and objreach, got {task!r}")
        setups = load_task_setups(task, n_setups=args.n_setups, selection=args.selection)
        base_stem = f"snapshots_{task}_n{args.n_setups}_{args.selection}_sim{int(not args.skip_sim_real)}"
        if shard_k is not None and shard_n is not None:
            shard_setups = [s for i, s in enumerate(setups) if i % shard_n == shard_k]
            cache_path = cache_dir / f"{base_stem}_s{shard_k}of{shard_n}.pkl"
            if cache_path.is_file():
                print(f"[h1_wrist] Shard already cached: {cache_path}")
                continue
            snaps = collect_h1_snapshots(
                task=task,
                setups=shard_setups,
                radii=radii,
                paper=bool(args.paper),
                skip_sim_real=bool(args.skip_sim_real),
                fast_reset=bool(args.fast_reset),
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as fh:
                pickle.dump(snaps, fh)
            print(f"[h1_wrist] Saved shard snapshot cache to {cache_path}")
            continue

        cache_path = cache_dir / f"{base_stem}.pkl"
        if cache_path.is_file():
            print(f"[h1_wrist] Loading cached snapshots from {cache_path} ...")
            with open(cache_path, "rb") as fh:
                snaps = pickle.load(fh)
        else:
            # Auto-merge completed shard caches if present
            shard_files = sorted(cache_dir.glob(f"{base_stem}_s*of*.pkl"))
            merged_from_shards = False
            if shard_files:
                n_expected = int(shard_files[0].stem.rsplit("of", 1)[1])
                expected_paths = [cache_dir / f"{base_stem}_s{k}of{n_expected}.pkl" for k in range(n_expected)]
                if all(p.is_file() for p in expected_paths):
                    print(f"[h1_wrist] Merging {n_expected} shard caches into {cache_path} ...")
                    by_key: dict[tuple[int, int, Any], dict[str, Any]] = {}
                    aux_fg = None
                    for sp in expected_paths:
                        with open(sp, "rb") as fh:
                            sd = pickle.load(fh)
                        for rec in sd.get("setups", []):
                            by_key[(int(rec["scene"]), int(rec["seed"]), rec.get("object"))] = rec
                        if aux_fg is None and sd.get("aux_foreign_goal_images") is not None:
                            aux_fg = sd["aux_foreign_goal_images"]
                    ordered = [
                        by_key[(int(s["scene"]), int(s["seed"]), s.get("object"))]
                        for s in setups
                        if (int(s["scene"]), int(s["seed"]), s.get("object")) in by_key
                    ]
                    snaps = {
                        "task": task,
                        "paper": bool(args.paper),
                        "radii_m": [float(r) for r in radii],
                        "skip_sim_real": bool(args.skip_sim_real),
                        "setups": ordered,
                        "aux_foreign_goal_images": aux_fg,
                    }
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(cache_path, "wb") as fh:
                        pickle.dump(snaps, fh)
                    print(f"[h1_wrist] Merged {len(ordered)}/{len(setups)} setups -> {cache_path}")
                    merged_from_shards = True
            if not merged_from_shards:
                snaps = collect_h1_snapshots(
                    task=task,
                    setups=setups,
                    radii=radii,
                    paper=bool(args.paper),
                    skip_sim_real=bool(args.skip_sim_real),
                    fast_reset=bool(args.fast_reset),
                )
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "wb") as fh:
                    pickle.dump(snaps, fh)
                print(f"[h1_wrist] Saved simulator snapshot cache to {cache_path}")
        task_snapshots[task] = snaps

    if args.collect_only:
        print(f"[h1_wrist] --collect-only complete for tasks={tasks}; cached in {cache_dir}")
        return []

    # Step 2: Load each model once, evaluate across all requested tasks
    all_results: list[dict[str, Any]] = []
    all_summary_rows: list[dict[str, Any]] = []

    for size in sizes:
        step = args.step or CKPT_STEP.get(size)
        ckpt_dir, weights_file = _resolve_weights_filename(args.models, size, step=step)
        ckpt_full = os.path.join(ckpt_dir, weights_file)
        precision = _resolve_precision(args.precision, size)
        chunk = args.chunk_size if args.chunk_size > 0 else (4 if size in ("1b", "2b", "4b", "8b") else 8)

        print(f"[h1_wrist] Loading wm-{size} ({ckpt_full}, precision={precision}, chunk={chunk}) ...")
        load_dev = "cpu" if size in ("4b", "8b") else args.device
        wm = WorldModel.load_pretrained(
            ckpt_dir,
            load_encoder=True,
            load_decoder=False,
            load_compiled=False,
            device=load_dev,
            weights_filename=weights_file,
        )
        if size in ("4b", "8b") and precision in ("fp16", "bf16"):
            from planners import run_client as _rc

            amp_dt = torch.bfloat16 if precision == "bf16" else torch.float16
            hw_info = _rc.cast_large_predictor_weights(wm, amp_dt)
            if hw_info.get("half_weights_cast"):
                print(
                    f"[h1_wrist] wm-{size}: cast {hw_info['half_weights_modules']} Linear/Conv modules to "
                    f"{hw_info['half_weights_dtype']} ({hw_info['predictor_param_gb_before']} -> "
                    f"{hw_info['predictor_param_gb_after']} GB)"
                )
        wm.to(args.device)
        wm.transition_model.eval()
        if wm.encoder is not None:
            wm.encoder.eval()

        try:
            for task in tasks:
                res = evaluate_model_on_snapshots(
                    wm=wm,
                    planners_core=planners_core,
                    snapshots=task_snapshots[task],
                    size=size,
                    checkpoint_path=ckpt_full,
                    device=args.device,
                    precision=precision,
                    chunk_size=chunk,
                )
                out_json = out_dir / f"h1_wrist_probe_{task}_{size}.json"
                with open(out_json, "w", encoding="utf-8") as fh:
                    json.dump(res, fh, indent=2)
                print(f"[h1_wrist] Wrote {out_json} ({res['elapsed_s']}s)")
                all_results.append(res)
                all_summary_rows.extend(res["summary"])
        finally:
            del wm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    write_summary_csv(all_summary_rows, out_dir / "h1_wrist_probe_summary.csv")
    plot_h1_wrist_probe(
        all_results,
        out_png=out_dir / "h1_wrist_probe.png",
        out_pdf=out_dir / "h1_wrist_probe.pdf",
    )
    print(f"[h1_wrist] Complete -> {out_dir}")
    return all_results


if __name__ == "__main__":
    main()
