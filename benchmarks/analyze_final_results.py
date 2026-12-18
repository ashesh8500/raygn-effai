#!/usr/bin/env python3
"""Strictly Programmatic Final Results Analyzer & LaTeX Table Generator (Zero Hand-Typed Numbers).

Walks RoboJEPA run directories produced by ``scripts/run_task.sh`` / ``scripts/run_final_suite.py``,
parses ``ep_*.npz``, ``plan_log.jsonl``, and ``config.txt``, enforces strict 1-to-1 setup key
pairing ``(scene, seed[, object])``, runs paired two-sided Wilcoxon signed-rank tests with
Holm-Bonferroni step-down correction + bootstrap 95% CIs, and emits:

  1. ``summary_tables.md``      Markdown summary & pairwise significance tables
  2. ``summary_metrics.csv``    Tidy per-planner summary metrics CSV
  3. ``pairwise_stats.json``    Full paired statistics & pairing diagnostics
  4. ``tables_generated.tex``   Booktabs IEEEtran-ready LaTeX tables (100% programmatic)
  5. ``claim_receipts.json``    Exact provenance audit linking every number to raw run paths & seeds

Usage:
  python scripts/analyze_final_results.py --root outputs/final_suite --out-dir outputs/final_analysis
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    from scipy.stats import wilcoxon as _scipy_wilcoxon
except ImportError:
    _scipy_wilcoxon = None

REPO_ROOT = Path(__file__).resolve().parent.parent

TASK_DEFAULT_METRIC: dict[str, str] = {
    "reach": "ncr",
    "objreach": "final_reward",
    "obstacle": "final_reward",
    "push": "final_reward",
}

KNOWN_SIZES: tuple[str, ...] = ("22m", "50m", "100m", "300m", "1b", "2b", "4b", "8b")
SHARD_SUFFIX_RE = re.compile(r"^(?P<base>.+)_shard(?P<idx>\d+)of(?P<total>\d+)$")
SUBDIR_SETUP_RE = re.compile(r"^s(?P<scene>\d+)_(?P<seed>\d+)$")
NPZ_SEED_RE = re.compile(r"^ep_ts(?P<seed>\d+)_\d+\.npz$")
DOMAIN_RE = re.compile(r"^(ball|box)\(([0-9.eE+-]+)\)$")

SetupKey = tuple[int | None, int, str | None]


def format_setup_key(key: SetupKey) -> str:
    scene, seed, obj = key
    prefix = f"s{scene}_seed{seed}" if scene is not None else f"seed{seed}"
    return f"{prefix}_{obj}" if obj else prefix


def _setup_key_sort(key: SetupKey) -> tuple[int, int, str]:
    scene, seed, obj = key
    return (-1 if scene is None else int(scene), int(seed), obj or "")


# ── Exact Statistical Tests (Pure NumPy/Python + Optional SciPy) ────────────────────────────────────────


def _average_ranks(abs_vals: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute 1-indexed midranks and tie group sizes for positive values."""
    n = len(abs_vals)
    order = np.argsort(abs_vals, kind="mergesort")
    sorted_v = abs_vals[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_sizes: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_r
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def _exact_wilcoxon_dp(ranks: np.ndarray, target_w: float) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value via DP over doubled integer midranks.

    Because every midrank is a half-integer, ``2 * r_i`` is ALWAYS an exact positive integer,
    yielding the exact sign-permutation tail probability even when ties are present.
    """
    doubled = [int(round(2.0 * float(r))) for r in ranks]
    target_2w = int(round(2.0 * float(target_w)))
    max_sum = sum(doubled)
    dp = [0] * (max_sum + 1)
    dp[0] = 1
    cur_max = 0
    for r2 in doubled:
        for s in range(cur_max, -1, -1):
            dp[s + r2] += dp[s]
        cur_max += r2
    tail = sum(dp[: min(target_2w, max_sum) + 1])
    total = 1 << len(doubled)
    return float(min(1.0, 2.0 * tail / total))


def wilcoxon_signed_rank(
    x: Sequence[float],
    y: Sequence[float],
    *,
    zero_tol: float = 1e-15,
    use_scipy: bool = True,
) -> dict[str, Any]:
    """Exact two-sided paired Wilcoxon signed-rank test (zero-differences dropped).

    Uses ``scipy.stats.wilcoxon`` when available (and requested), with an exact DP
    fallback (n_nz <= 25) and tie-corrected normal approximation (n_nz > 25).
    """
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.shape != ya.shape:
        raise ValueError(f"Paired arrays must have equal length: {xa.shape} vs {ya.shape}")
    mask = np.isfinite(xa) & np.isfinite(ya)
    diffs = xa[mask] - ya[mask]
    n_total = int(diffs.size)
    if n_total == 0:
        return {"statistic": float("nan"), "p_value": float("nan"), "n_pairs": 0, "n_nonzero": 0, "method": "empty"}

    nz = diffs[np.abs(diffs) > zero_tol]
    n_nz = int(nz.size)
    if n_nz == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_pairs": n_total, "n_nonzero": 0, "method": "all_zero"}

    ranks, tie_sizes = _average_ranks(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    w_stat = min(w_plus, w_minus)

    if use_scipy and _scipy_wilcoxon is not None:
        res = _scipy_wilcoxon(xa[mask], ya[mask], zero_method="wilcox", alternative="two-sided")
        return {
            "statistic": float(res.statistic),
            "p_value": float(res.pvalue),
            "n_pairs": n_total,
            "n_nonzero": n_nz,
            "method": "scipy",
        }

    if n_nz <= 25:
        p_val = _exact_wilcoxon_dp(ranks, w_stat)
        return {
            "statistic": w_stat,
            "p_value": p_val,
            "n_pairs": n_total,
            "n_nonzero": n_nz,
            "method": "exact_dp",
        }

    mu = n_nz * (n_nz + 1.0) / 4.0
    var = n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0
    if tie_sizes:
        var -= sum(t * (t * t - 1.0) for t in tie_sizes) / 48.0
    if var <= 0.0:
        p_val = 1.0
    else:
        z = (abs(w_plus - mu) - 0.5) / math.sqrt(var)
        p_val = float(math.erfc(max(z, 0.0) / math.sqrt(2.0)))
    return {
        "statistic": w_stat,
        "p_value": min(1.0, max(0.0, p_val)),
        "n_pairs": n_total,
        "n_nonzero": n_nz,
        "method": "normal_approx",
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserving NaN positions)."""
    p_arr = [float(p) for p in p_values]
    finite_idx = [i for i, p in enumerate(p_arr) if math.isfinite(p)]
    m = len(finite_idx)
    out = [float("nan")] * len(p_arr)
    if m == 0:
        return out

    order = sorted(finite_idx, key=lambda i: p_arr[i])
    running_max = 0.0
    for rank, orig_i in enumerate(order):
        scaled = (m - rank) * p_arr[orig_i]
        running_max = max(running_max, scaled)
        out[orig_i] = min(1.0, max(0.0, running_max))
    return out


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap (1-alpha) confidence interval for the sample mean."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def win_tie_loss(
    x: Sequence[float],
    y: Sequence[float],
    *,
    higher_is_better: bool = True,
    tol: float = 1e-9,
) -> dict[str, int]:
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(xa) & np.isfinite(ya)
    d = xa[mask] - ya[mask]
    if not higher_is_better:
        d = -d
    wins = int(np.sum(d > tol))
    losses = int(np.sum(d < -tol))
    ties = int(d.size - wins - losses)
    return {"wins": wins, "ties": ties, "losses": losses}


# ── Run Directory Parsing (ep_*.npz, plan_log.jsonl, config.txt) ────────────────────────────────────────


@dataclass
class EpisodeRecord:
    setup_key: SetupKey
    seed: int
    scene: int | None
    obj: str | None
    source_dir: str
    npz_path: str
    n_steps: int
    final_reward: float
    ncr: float
    d_T_cm: float
    d_0_cm: float
    rollouts: float
    backwards: float
    eq_fwd: float
    plan_s: float
    in_loop_s: float
    seq_calls: float
    gpu_mem_peak_gb: float
    J_exec_step0: float
    hit_boundary_frac: float
    alpha_hist: list[float] = field(default_factory=list)
    object_fell: bool | None = None
    has_cold_call: bool = False
    steady_plan_s: float = float("nan")
    cold_overhead_s: float = 0.0


@dataclass
class PlannerRun:
    task: str
    size: str
    tag: str
    source_dirs: list[str]
    config_meta: dict[str, Any]
    episodes: dict[SetupKey, EpisodeRecord]


def _load_setup_lookup(task: str, setups_dir: Path | None) -> dict[int, tuple[int, str | None]]:
    """Map seed -> (scene, object) from canonical setups/<task>.txt if present."""
    if setups_dir is None:
        return {}
    p = setups_dir / f"{task}.txt"
    if not p.is_file():
        return {}
    out: dict[int, tuple[int, str | None]] = {}
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 2:
                sc = int(parts[0])
                sd = int(parts[1])
                obj = parts[2] if len(parts) >= 3 else None
                out[sd] = (sc, obj)
    return out


def parse_config_txt(cfg_path: Path) -> tuple[dict[str, Any], dict[int, tuple[int | None, str | None]]]:
    """Parse scripts/run_task.sh config.txt -> (run_meta, seed -> (scene, object))."""
    meta: dict[str, Any] = {}
    seed_map: dict[int, tuple[int | None, str | None]] = {}
    if not cfg_path.is_file():
        return meta, seed_map

    with open(cfg_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("seeds="):
                m_seeds = re.search(r"^seeds=(.*?)\s+task=(\S+)", line)
                m_scene = re.search(r"\bscene=(\d+)", line)
                m_obj = re.search(r"--object_reach_object_name\s+(\S+)", line)
                m_steps = re.search(r"\bsteps=(\d+)", line)
                m_paper = re.search(r"\bpaper=(\d+)", line)
                scene_val = int(m_scene.group(1)) if m_scene else None
                obj_val = m_obj.group(1) if m_obj else None
                task_val = m_seeds.group(2) if m_seeds else meta.get("task", "")
                paper_val = int(m_paper.group(1)) if m_paper else int(meta.get("paper", 1))
                # Normalize modulo-mapped kitchen indices matching scripts/run_task.sh
                if scene_val is not None:
                    if task_val == "objreach" and paper_val == 1:
                        scene_val = scene_val % 9
                    elif task_val == "push":
                        scene_val = scene_val % 10
                if m_seeds:
                    meta["task"] = task_val
                    for tok in m_seeds.group(1).split():
                        if tok.lstrip("-").isdigit():
                            seed_map[int(tok)] = (scene_val, obj_val)
                if m_steps:
                    meta["steps"] = int(m_steps.group(1))
                if m_paper:
                    meta["paper"] = int(m_paper.group(1))
            elif line.startswith("embodiment="):
                for key in ("embodiment", "size", "step", "rollout", "cutoff", "maxnorm"):
                    m = re.search(rf"\b{key}=(\S+)", line)
                    if m:
                        meta[key] = m.group(1)
                m_samp = re.search(r"\bsamples=(\d+)\s*x\s*(\d+)", line)
                if m_samp:
                    meta["samples"] = int(m_samp.group(1))
                    meta["num_batches"] = int(m_samp.group(2))
            elif "=" in line and " " not in line.split("=", 1)[0]:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta, seed_map


def _infer_size_from_tag(tag: str) -> str:
    low = tag.lower()
    for sz in KNOWN_SIZES:
        if low.startswith(f"{sz}_") or low.endswith(f"_{sz}") or f"_{sz}_" in low:
            return sz
    return "unknown"


def _infer_task_from_path(run_dir: Path, meta: dict[str, Any]) -> str:
    if "task" in meta and meta["task"]:
        return str(meta["task"])
    parent = run_dir.parent.name.lower()
    for t in ("objreach", "obstacle", "push", "reach"):
        if parent == t or parent == f"{t}_paper" or parent.startswith(f"{t}_"):
            return t
    return "unknown"


def _compute_boundary_hit_from_action(call: dict[str, Any], tol: float = 2e-3) -> float | None:
    if "hit_boundary_frac" in call and call["hit_boundary_frac"] is not None:
        return float(call["hit_boundary_frac"])
    if "hit_boundary" in call and call["hit_boundary"] is not None:
        return 1.0 if bool(call["hit_boundary"]) else 0.0
    action = call.get("action")
    dom = call.get("domain")
    if not action or not isinstance(dom, str):
        return None
    m = DOMAIN_RE.match(dom.strip())
    if not m:
        return None
    kind, radius = m.group(1), float(m.group(2))
    arr = np.asarray(action, dtype=np.float64).reshape(-1, 3)
    if arr.size == 0:
        return None
    if kind == "box":
        hits = np.max(np.abs(arr), axis=-1) >= (radius - tol)
    else:
        hits = np.linalg.norm(arr, axis=-1) >= (radius - tol)
    return float(np.mean(hits))


def _extract_call_alphas(call: dict[str, Any]) -> list[float]:
    raw = call.get("alphas", call.get("alpha_hist"))
    if not raw or not isinstance(raw, list):
        return []
    out: list[float] = []
    for item in raw:
        if isinstance(item, list):
            for sub in item:
                if isinstance(sub, (int, float)) and math.isfinite(float(sub)):
                    out.append(float(sub))
        elif isinstance(item, (int, float)) and math.isfinite(float(item)):
            out.append(float(item))
    return out


def _parse_plan_log_lines(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with open(log_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return rows


def _summarize_episode_calls(ep_calls: list[dict[str, Any]]) -> dict[str, Any]:
    if not ep_calls:
        return {
            "rollouts": float("nan"),
            "backwards": float("nan"),
            "eq_fwd": float("nan"),
            "plan_s": float("nan"),
            "in_loop_s": float("nan"),
            "seq_calls": float("nan"),
            "gpu_mem_peak_gb": float("nan"),
            "J_exec_step0": float("nan"),
            "hit_boundary_frac": float("nan"),
            "alpha_hist": [],
        }

    rollouts = float(sum(float(c.get("rollouts", 0)) for c in ep_calls))
    backwards = float(sum(float(c.get("backwards", 0)) for c in ep_calls))
    eq_fwd = rollouts + 2.0 * backwards
    plan_s = float(sum(float(c.get("seconds", 0.0)) for c in ep_calls))

    has_cold_call = any(c.get("call") == 0 for c in ep_calls)
    warm_secs = [float(c.get("seconds", 0.0)) for c in ep_calls if c.get("call") != 0 and c.get("seconds") is not None]
    cold_secs = [float(c.get("seconds", 0.0)) for c in ep_calls if c.get("call") == 0 and c.get("seconds") is not None]
    if has_cold_call and warm_secs and cold_secs:
        med_warm = float(np.median(warm_secs))
        cold_overhead_s = max(0.0, float(sum(s - med_warm for s in cold_secs)))
        steady_plan_s = plan_s - cold_overhead_s
    else:
        cold_overhead_s = 0.0
        steady_plan_s = plan_s

    # Strict raw timestamp in-loop wall clock (never fabricated from plan_s!)
    in_loop_s = float("nan")
    t_first = ep_calls[0].get("t_start")
    t_last = ep_calls[-1].get("t_end")
    if t_last is None and ep_calls[-1].get("t_start") is not None and ep_calls[-1].get("seconds") is not None:
        t_last = float(ep_calls[-1]["t_start"]) + float(ep_calls[-1]["seconds"])
    if t_first is not None and t_last is not None:
        diff_t = float(t_last) - float(t_first)
        if math.isfinite(diff_t) and diff_t >= 0.0:
            in_loop_s = diff_t

    # Sequential predictor calls (only when explicitly logged)
    seq_vals: list[float] = []
    for c in ep_calls:
        val = None
        for sk in ("seq_calls", "sequential_calls", "n_seq_calls"):
            if sk in c and c[sk] is not None:
                val = float(c[sk])
                break
        if val is not None and math.isfinite(val):
            seq_vals.append(val)
    seq_calls = float(sum(seq_vals)) if len(seq_vals) == len(ep_calls) else float("nan")

    mems = [float(c["gpu_mem_peak_gb"]) for c in ep_calls if c.get("gpu_mem_peak_gb") is not None]
    gpu_mem_peak_gb = float(max(mems)) if mems else float("nan")

    j0 = float(ep_calls[0]["J_exec"]) if ep_calls[0].get("J_exec") is not None else float("nan")

    b_hits = [v for c in ep_calls if (v := _compute_boundary_hit_from_action(c)) is not None]
    hit_boundary_frac = float(np.mean(b_hits)) if b_hits else float("nan")

    alphas: list[float] = []
    for c in ep_calls:
        alphas.extend(_extract_call_alphas(c))

    return {
        "rollouts": rollouts,
        "backwards": backwards,
        "eq_fwd": eq_fwd,
        "plan_s": plan_s,
        "in_loop_s": in_loop_s,
        "has_cold_call": has_cold_call,
        "steady_plan_s": steady_plan_s,
        "cold_overhead_s": cold_overhead_s,
        "seq_calls": seq_calls,
        "gpu_mem_peak_gb": gpu_mem_peak_gb,
        "J_exec_step0": j0,
        "hit_boundary_frac": hit_boundary_frac,
        "alpha_hist": alphas,
    }


def _parse_npz_metrics(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=True) as z:
        # Strict priority: object_push first because push npz files also carry object_reach_* keys!
        prefix = next(
            (
                p
                for p in ("env_info_object_push_", "env_info_object_reach_", "env_info_reach_")
                if (p + "reward") in z.files
            ),
            None,
        )
        if prefix is not None:
            rew = np.asarray(z[prefix + "reward"], dtype=np.float64).reshape(-1)
            dist = (
                np.asarray(z[prefix + "distance_to_goal"], dtype=np.float64).reshape(-1)
                if (prefix + "distance_to_goal") in z.files
                else np.array([], dtype=np.float64)
            )
            d0_arr = (
                np.asarray(z[prefix + "d0"], dtype=np.float64).reshape(-1)
                if (prefix + "d0") in z.files
                else np.array([], dtype=np.float64)
            )
        elif "env_rewards" in z.files:
            rew = np.asarray(z["env_rewards"], dtype=np.float64).reshape(-1)
            dist = np.array([], dtype=np.float64)
            d0_arr = np.array([], dtype=np.float64)
        else:
            raise KeyError(f"No recognized reward key in {npz_path} (keys={z.files})")

        fell = None
        if "env_info_object_reach_object_fell" in z.files:
            fell = bool(np.any(np.asarray(z["env_info_object_reach_object_fell"]).astype(bool)))

        return {
            "n_steps": int(rew.size),
            "final_reward": float(rew[-1]) if rew.size else float("nan"),
            "ncr": float(np.mean(rew)) if rew.size else float("nan"),
            "d_T_cm": 100.0 * float(dist[-1]) if dist.size else float("nan"),
            "d_0_cm": 100.0 * float(d0_arr[0]) if d0_arr.size else float("nan"),
            "object_fell": fell,
        }


def parse_run_directories(
    run_dirs: Sequence[Path],
    tag: str,
    *,
    task_hint: str | None = None,
    setups_dir: Path | None = None,
) -> PlannerRun:
    """Parse one planner run (or pooled list of shard directories) into a PlannerRun."""
    merged_meta: dict[str, Any] = {}
    episodes: dict[SetupKey, EpisodeRecord] = {}
    reward_fingerprints: dict[SetupKey, tuple[str, float, float]] = {}

    # Detect task early for canonical setup fallback lookup
    inferred_task = task_hint
    for d in run_dirs:
        m, _ = parse_config_txt(d / "config.txt")
        merged_meta.update(m)
        cm_path = d / "compile_meta.json"
        if cm_path.is_file():
            try:
                cm = json.loads(cm_path.read_text(encoding="utf-8"))
                if isinstance(cm, dict):
                    merged_meta.setdefault("PLAN_COMPILE", str(int(bool(cm.get("plan_compile", False)))))
                    if cm.get("precision_resolved"):
                        merged_meta.setdefault("PLAN_PRECISION", str(cm["precision_resolved"]))
                    if cm.get("gpu_name"):
                        merged_meta["gpu_name"] = str(cm["gpu_name"])
                    if cm.get("compile_status"):
                        merged_meta["compile_status"] = str(cm["compile_status"])
            except Exception:
                pass
        if not inferred_task or inferred_task == "unknown":
            inferred_task = _infer_task_from_path(d, m)
    inferred_task = inferred_task or "unknown"
    canonical_lookup = _load_setup_lookup(inferred_task, setups_dir)

    size = str(merged_meta.get("size") or _infer_size_from_tag(tag))

    for d in run_dirs:
        _, cfg_seed_map = parse_config_txt(d / "config.txt")
        root_log = _parse_plan_log_lines(d / "plan_log.jsonl")

        # Collect episode candidates: both flat ep_ts<seed>_0.npz and per-setup subdirs s<scene>_<seed>/ep_0.npz
        candidates: list[tuple[int | None, int, Path, list[dict[str, Any]]]] = []

        for npz_p in sorted(d.glob("ep_ts*_*.npz")):
            m = NPZ_SEED_RE.match(npz_p.name)
            if not m:
                continue
            seed = int(m.group("seed"))
            calls = [c for c in root_log if c.get("seed") == seed]
            starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
            ep_calls = calls[starts[-1] :] if starts else calls
            candidates.append((None, seed, npz_p, ep_calls))

        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            ms = SUBDIR_SETUP_RE.match(sub.name)
            if not ms:
                continue
            sc = int(ms.group("scene"))
            seed = int(ms.group("seed"))
            npz_p = sub / "ep_0.npz"
            if not npz_p.is_file():
                alts = sorted(sub.glob("ep_ts*_*.npz"))
                npz_p = alts[0] if alts else npz_p
            if not npz_p.is_file():
                continue
            sub_log = _parse_plan_log_lines(sub / "plan_log.jsonl")
            if sub_log:
                calls = [c for c in sub_log if c.get("seed") in (None, seed)]
            else:
                calls = [c for c in root_log if c.get("seed") == seed]
            starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
            ep_calls = calls[starts[-1] :] if starts else calls
            candidates.append((sc, seed, npz_p, ep_calls))

        cfg_scenes_unique = {sc for sc, _ in cfg_seed_map.values() if sc is not None}
        can_scenes_for_dir = {
            canonical_lookup[sd][0]
            for _, sd, _, _ in candidates
            if sd in canonical_lookup and canonical_lookup[sd][0] is not None
        }
        is_batched_placeholder_cfg = (
            len(cfg_scenes_unique) == 1
            and len(can_scenes_for_dir) > 1
        )

        for sub_scene, seed, npz_p, ep_calls in candidates:
            cfg_sc, cfg_obj = cfg_seed_map.get(seed, (None, None))
            can_sc, can_obj = canonical_lookup.get(seed, (None, None))
            if sub_scene is not None:
                scene = sub_scene
            elif is_batched_placeholder_cfg and can_sc is not None:
                scene = can_sc
            else:
                scene = cfg_sc if cfg_sc is not None else can_sc
            obj = cfg_obj if cfg_obj is not None else can_obj
            key: SetupKey = (scene, seed, obj)

            npz_m = _parse_npz_metrics(npz_p)
            call_m = _summarize_episode_calls(ep_calls)

            if key in reward_fingerprints:
                prev_dir, prev_fin, prev_ncr = reward_fingerprints[key]
                if not (math.isclose(prev_fin, npz_m["final_reward"], rel_tol=1e-6, abs_tol=1e-6)
                        and math.isclose(prev_ncr, npz_m["ncr"], rel_tol=1e-6, abs_tol=1e-6)):
                    raise ValueError(
                        f"Conflicting duplicate setup {format_setup_key(key)} for tag {tag!r} in "
                        f"{prev_dir} (final={prev_fin:.4f}) vs {d} (final={npz_m['final_reward']:.4f})"
                    )
                continue
            reward_fingerprints[key] = (str(d), npz_m["final_reward"], npz_m["ncr"])

            episodes[key] = EpisodeRecord(
                setup_key=key,
                seed=seed,
                scene=scene,
                obj=obj,
                source_dir=str(d.resolve()),
                npz_path=str(npz_p.resolve()),
                n_steps=npz_m["n_steps"],
                final_reward=npz_m["final_reward"],
                ncr=npz_m["ncr"],
                d_T_cm=npz_m["d_T_cm"],
                d_0_cm=npz_m["d_0_cm"],
                rollouts=call_m["rollouts"],
                backwards=call_m["backwards"],
                eq_fwd=call_m["eq_fwd"],
                plan_s=call_m["plan_s"],
                in_loop_s=call_m["in_loop_s"],
                has_cold_call=bool(call_m.get("has_cold_call", False)),
                steady_plan_s=float(call_m.get("steady_plan_s", call_m["plan_s"])),
                cold_overhead_s=float(call_m.get("cold_overhead_s", 0.0)),
                seq_calls=call_m["seq_calls"],
                gpu_mem_peak_gb=call_m["gpu_mem_peak_gb"],
                J_exec_step0=call_m["J_exec_step0"],
                hit_boundary_frac=call_m["hit_boundary_frac"],
                alpha_hist=call_m["alpha_hist"],
                object_fell=npz_m["object_fell"],
            )

    return PlannerRun(
        task=inferred_task,
        size=size,
        tag=tag,
        source_dirs=[str(d.resolve()) for d in run_dirs],
        config_meta=merged_meta,
        episodes=episodes,
    )


def discover_runs(
    root: Path,
    *,
    tasks_filter: set[str] | None = None,
    tags_filter: list[str] | None = None,
    pool_shards: bool = True,
    setups_dir: Path | None = None,
) -> list[PlannerRun]:
    """Walk root (suite root with <task>_paper/ subdirs OR single task dir) and parse all runs."""
    if not root.is_dir():
        raise FileNotFoundError(f"Runs root directory not found: {root}")

    # Determine whether root holds task subdirs (<task>_paper) or directly holds planner run folders
    task_dirs: list[tuple[str | None, Path]] = []
    child_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    known_task_subdirs = [
        p for p in child_dirs
        if p.name in ("reach", "reach_paper", "objreach", "objreach_paper", "obstacle", "obstacle_paper", "push", "push_paper")
    ]
    if known_task_subdirs:
        for td in known_task_subdirs:
            tname = td.name.replace("_paper", "")
            if tasks_filter and tname not in tasks_filter:
                continue
            task_dirs.append((tname, td))
    else:
        task_dirs.append((None, root))

    parsed: list[PlannerRun] = []
    for task_hint, tdir in task_dirs:
        if tags_filter:
            for spec in tags_filter:
                parts = [tdir / part for part in spec.split("+")]
                existing = [p for p in parts if p.is_dir()]
                if not existing:
                    continue
                run = parse_run_directories(existing, tag=spec, task_hint=task_hint, setups_dir=setups_dir)
                if run.episodes:
                    parsed.append(run)
            continue

        # Group run folders, optionally pooling <base>_shard<i>of<n>
        grouped: dict[str, list[Path]] = {}
        for sub in sorted(p for p in tdir.iterdir() if p.is_dir()):
            if sub.name in ("analysis", "worker_logs", "figures"):
                continue
            base_tag = sub.name
            if pool_shards:
                m = SHARD_SUFFIX_RE.match(sub.name)
                if m:
                    base_tag = m.group("base")
            grouped.setdefault(base_tag, []).append(sub)

        for tag_name, dirs in sorted(grouped.items()):
            run = parse_run_directories(dirs, tag=tag_name, task_hint=task_hint, setups_dir=setups_dir)
            if run.episodes:
                if tasks_filter and run.task not in tasks_filter:
                    continue
                parsed.append(run)
    return parsed


# ── Strict Pairing Verification & Summary Statistics ────────────────────────────────────────────────────


def verify_pairing(
    run_a: PlannerRun,
    run_b: PlannerRun,
    *,
    emit_warning: bool = True,
) -> tuple[list[SetupKey], str | None]:
    """Verify exact 1-to-1 setup key match; emit loud PAIRING_WARNING if mismatched."""
    keys_a = set(run_a.episodes.keys())
    keys_b = set(run_b.episodes.keys())
    common = sorted(keys_a & keys_b, key=_setup_key_sort)
    only_a = sorted(keys_a - keys_b, key=_setup_key_sort)
    only_b = sorted(keys_b - keys_a, key=_setup_key_sort)
    warning_msg: str | None = None
    if only_a or only_b:
        warning_msg = (
            f"PAIRING_WARNING [{run_a.task}/{run_a.size}]: setup mismatch between "
            f"{run_a.tag} (n={len(keys_a)}) and {run_b.tag} (n={len(keys_b)}): "
            f"common={len(common)}, only_in_{run_a.tag}={[format_setup_key(k) for k in only_a]}, "
            f"only_in_{run_b.tag}={[format_setup_key(k) for k in only_b]}. "
            "Paired statistics strictly computed on the verified common intersection."
        )
        if emit_warning:
            print(warning_msg, file=sys.stderr)
    return common, warning_msg


def _stat_bundle(values: Sequence[float], seed: int = 0) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    ci_lo, ci_hi = bootstrap_mean_ci(arr, n_boot=4000, seed=seed)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def summarize_planner_run(run: PlannerRun, keys: Sequence[SetupKey] | None = None) -> dict[str, Any]:
    """Compute full programmatic summary metrics for one PlannerRun over given (or all) setup keys."""
    use_keys = sorted(run.episodes.keys(), key=_setup_key_sort) if keys is None else list(keys)
    eps = [run.episodes[k] for k in use_keys]

    all_alphas: list[float] = []
    for ep in eps:
        all_alphas.extend(ep.alpha_hist)
    nz_alphas = [a for a in all_alphas if a > 0.0]

    def _col(attr: str) -> list[float]:
        return [float(getattr(ep, attr)) for ep in eps]

    final_s = _stat_bundle(_col("final_reward"), seed=101)
    ncr_s = _stat_bundle(_col("ncr"), seed=102)
    dt_s = _stat_bundle(_col("d_T_cm"), seed=103)
    d0_s = _stat_bundle(_col("d_0_cm"), seed=104)
    roll_s = _stat_bundle(_col("rollouts"), seed=105)
    bwd_s = _stat_bundle(_col("backwards"), seed=106)
    eq_s = _stat_bundle(_col("eq_fwd"), seed=107)
    plan_s = _stat_bundle(_col("plan_s"), seed=108)
    warm_eps = [ep for ep in eps if not ep.has_cold_call]
    steady_plan_vals = [float(ep.plan_s) for ep in warm_eps] if warm_eps else _col("steady_plan_s")
    steady_inloop_vals = [float(ep.in_loop_s) for ep in warm_eps] if warm_eps else [
        float(ep.in_loop_s) - float(ep.cold_overhead_s) for ep in eps
    ]
    steady_plan_s = _stat_bundle(steady_plan_vals, seed=113)
    steady_inloop_s = _stat_bundle(steady_inloop_vals, seed=114)
    cold_vals = [float(ep.cold_overhead_s) for ep in eps if ep.has_cold_call and ep.cold_overhead_s > 0.0]
    cold_overhead_mean = float(np.mean(cold_vals)) if cold_vals else 0.0
    inloop_s = _stat_bundle(_col("in_loop_s"), seed=109)
    seq_s = _stat_bundle(_col("seq_calls"), seed=110)
    mem_s = _stat_bundle(_col("gpu_mem_peak_gb"), seed=111)
    hb_s = _stat_bundle(_col("hit_boundary_frac"), seed=112)

    key_strs = [format_setup_key(k) for k in use_keys]
    key_sha = hashlib.sha256(",".join(key_strs).encode("utf-8")).hexdigest()[:16]

    return {
        "task": run.task,
        "size": run.size,
        "tag": run.tag,
        "n_episodes": len(eps),
        "setup_keys": key_strs,
        "setup_keys_sha16": key_sha,
        "source_dirs": run.source_dirs,
        "compiled": run.config_meta.get("PLAN_COMPILE"),
        "precision": run.config_meta.get("PLAN_PRECISION"),
        "final_reward_mean": final_s["mean"],
        "final_reward_std": final_s["std"],
        "final_reward_median": final_s["median"],
        "final_reward_ci_lo": final_s["ci_lo"],
        "final_reward_ci_hi": final_s["ci_hi"],
        "ncr_mean": ncr_s["mean"],
        "ncr_std": ncr_s["std"],
        "ncr_median": ncr_s["median"],
        "ncr_ci_lo": ncr_s["ci_lo"],
        "ncr_ci_hi": ncr_s["ci_hi"],
        "d_T_cm_mean": dt_s["mean"],
        "d_T_cm_std": dt_s["std"],
        "d_T_cm_median": dt_s["median"],
        "d_0_cm_mean": d0_s["mean"],
        "rollouts_mean": roll_s["mean"],
        "backwards_mean": bwd_s["mean"],
        "eq_fwd_mean": eq_s["mean"],
        "plan_s_mean": plan_s["mean"],
        "plan_s_median": plan_s["median"],
        "plan_s_steady_mean": steady_plan_s["mean"],
        "plan_s_steady_median": steady_plan_s["median"],
        "in_loop_s_mean": inloop_s["mean"],
        "in_loop_s_steady_mean": steady_inloop_s["mean"],
        "cold_compile_overhead_s_mean": cold_overhead_mean,
        "n_warm_episodes": len(warm_eps),
        "cem_roofline": run.config_meta.get("PLAN_CEM_ROOFLINE"),
        "seq_calls_mean": seq_s["mean"],
        "gpu_mem_peak_gb_mean": mem_s["mean"],
        "hit_boundary_frac_mean": hb_s["mean"],
        "alpha_count": len(nz_alphas),
        "alpha_median": float(np.median(nz_alphas)) if nz_alphas else float("nan"),
        "alpha_frac_ge_4": float(np.mean([a >= 4.0 for a in nz_alphas])) if nz_alphas else float("nan"),
    }


def compute_group_pairwise_stats(
    runs: Sequence[PlannerRun],
    metrics: Sequence[tuple[str, bool]] = (
        ("final_reward", True),
        ("ncr", True),
        ("d_T_cm", False),
    ),
    *,
    n_boot: int = 10_000,
    emit_warnings: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compute paired Wilcoxon + Holm-Bonferroni + W/T/L + 95% CIs across all pairs in a (task, size) group."""
    ordered = sorted(runs, key=lambda r: r.tag)
    warnings_out: list[str] = []
    all_pairs: list[dict[str, Any]] = []

    # Group-level pairing check
    if len(ordered) >= 2:
        ref_keys = set(ordered[0].episodes.keys())
        for other in ordered[1:]:
            if set(other.episodes.keys()) != ref_keys:
                w = (
                    f"PAIRING_WARNING [{ordered[0].task}/{ordered[0].size}]: "
                    f"Group setup sets differ across planners ({ordered[0].tag} n={len(ref_keys)} vs "
                    f"{other.tag} n={len(other.episodes)})."
                )
                if emit_warnings:
                    print(w, file=sys.stderr)
                warnings_out.append(w)

    # Precompute pair intersections once
    pair_intersections: list[tuple[PlannerRun, PlannerRun, list[SetupKey], str | None]] = []
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            common, warn = verify_pairing(ordered[i], ordered[j], emit_warning=emit_warnings)
            if warn:
                warnings_out.append(warn)
            pair_intersections.append((ordered[i], ordered[j], common, warn))

    # For each metric family, run Wilcoxon on all pairs and apply Holm-Bonferroni step-down across the family
    for metric_name, higher_is_better in metrics:
        family_records: list[dict[str, Any]] = []
        raw_ps: list[float] = []

        for pair_idx, (ra, rb, common, warn) in enumerate(pair_intersections):
            xa = [float(getattr(ra.episodes[k], metric_name)) for k in common]
            xb = [float(getattr(rb.episodes[k], metric_name)) for k in common]
            diffs = [a - b for a, b in zip(xa, xb) if math.isfinite(a) and math.isfinite(b)]

            wtest = wilcoxon_signed_rank(xa, xb)
            wtl = win_tie_loss(xa, xb, higher_is_better=higher_is_better)
            ci_lo, ci_hi = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=1000 + pair_idx)

            rec = {
                "task": ra.task,
                "size": ra.size,
                "metric": metric_name,
                "higher_is_better": higher_is_better,
                "planner_a": ra.tag,
                "planner_b": rb.tag,
                "n_a": len(ra.episodes),
                "n_b": len(rb.episodes),
                "n_common": len(common),
                "common_setup_keys": [format_setup_key(k) for k in common],
                "pairing_warning": warn,
                "mean_a": float(np.nanmean(xa)) if xa else float("nan"),
                "mean_b": float(np.nanmean(xb)) if xb else float("nan"),
                "mean_diff_a_minus_b": float(np.mean(diffs)) if diffs else float("nan"),
                "median_diff_a_minus_b": float(np.median(diffs)) if diffs else float("nan"),
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "wins_a": wtl["wins"],
                "ties": wtl["ties"],
                "losses_a": wtl["losses"],
                "wilcoxon_statistic": wtest["statistic"],
                "wilcoxon_n_nonzero": wtest["n_nonzero"],
                "wilcoxon_method": wtest["method"],
                "p_raw": wtest["p_value"],
                "p_holm": float("nan"),
            }
            family_records.append(rec)
            raw_ps.append(wtest["p_value"])

        adj_ps = holm_bonferroni(raw_ps)
        for rec, p_adj in zip(family_records, adj_ps):
            rec["p_holm"] = p_adj
            all_pairs.append(rec)

    return all_pairs, warnings_out


# ── Emitters: Markdown, CSV, JSON, Booktabs IEEEtran LaTeX, Claim Receipts ──────────────────────────────


def _fmt(val: float, spec: str = ".3f", dash: str = "---") -> str:
    if val is None or not math.isfinite(float(val)):
        return dash
    return format(float(val), spec)


def _tex_escape(text: str) -> str:
    return text.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def write_summary_csv(rows: Sequence[dict[str, Any]], out_csv: Path) -> None:
    if not rows:
        out_csv.write_text("", encoding="utf-8")
        return
    cols = [
        "task",
        "size",
        "tag",
        "n_episodes",
        "setup_keys_sha16",
        "compiled",
        "precision",
        "final_reward_mean",
        "final_reward_std",
        "final_reward_median",
        "final_reward_ci_lo",
        "final_reward_ci_hi",
        "ncr_mean",
        "ncr_std",
        "ncr_median",
        "d_T_cm_mean",
        "d_T_cm_std",
        "d_T_cm_median",
        "d_0_cm_mean",
        "rollouts_mean",
        "backwards_mean",
        "eq_fwd_mean",
        "plan_s_mean",
        "plan_s_steady_mean",
        "plan_s_steady_median",
        "in_loop_s_mean",
        "in_loop_s_steady_mean",
        "cold_compile_overhead_s_mean",
        "seq_calls_mean",
        "gpu_mem_peak_gb_mean",
        "hit_boundary_frac_mean",
        "alpha_count",
        "alpha_median",
        "alpha_frac_ge_4",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out_r = {}
            for c in cols:
                v = r.get(c)
                if isinstance(v, float) and not math.isfinite(v):
                    out_r[c] = ""
                else:
                    out_r[c] = "" if v is None else v
            w.writerow(out_r)


def render_markdown_report(
    grouped_summaries: dict[tuple[str, str], list[dict[str, Any]]],
    grouped_pairs: dict[tuple[str, str], list[dict[str, Any]]],
    warnings_list: Sequence[str],
) -> str:
    lines: list[str] = ["# RoboJEPA Final Benchmark Analysis (Programmatically Generated)", ""]
    if warnings_list:
        lines.append("## Pairing Warnings")
        for w in warnings_list:
            lines.append(f"- `{w}`")
        lines.append("")

    for (task, size), rows in sorted(grouped_summaries.items()):
        lines.append(f"## Task: `{task}` · Scale: `wm-{size}`")
        lines.append("")
        lines.append(
            "| Planner | n | Final (mean ± std [med]) | NCR | d_T (cm) | Rollouts | Bwd | Eq. Fwd | Plan (s) | In-Loop (s) | Seq Calls | Hit-Bnd (%) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            fin_str = f"{_fmt(r['final_reward_mean'])} ± {_fmt(r['final_reward_std'])} [{_fmt(r['final_reward_median'])}]"
            hb_pct = 100.0 * r["hit_boundary_frac_mean"] if math.isfinite(r["hit_boundary_frac_mean"]) else float("nan")
            lines.append(
                f"| `{r['tag']}` | {r['n_episodes']} | {fin_str} | {_fmt(r['ncr_mean'])} | "
                f"{_fmt(r['d_T_cm_mean'], '.2f')} | {_fmt(r['rollouts_mean'], ',.0f')} | "
                f"{_fmt(r['backwards_mean'], ',.0f')} | {_fmt(r['eq_fwd_mean'], ',.0f')} | "
                f"{_fmt(r['plan_s_mean'], '.2f')} | {_fmt(r['in_loop_s_mean'], '.2f')} | "
                f"{_fmt(r['seq_calls_mean'], ',.1f')} | {_fmt(hb_pct, '.1f')} |"
            )
        lines.append("")

        primary_metric = TASK_DEFAULT_METRIC.get(task, "final_reward")
        pairs = [p for p in grouped_pairs.get((task, size), []) if p["metric"] == primary_metric]
        if pairs:
            lines.append(f"### Paired Wilcoxon + Holm-Bonferroni (`{primary_metric}`)")
            lines.append("")
            lines.append("| Planner A | Planner B | n_common | Δ(A−B) [95% CI] | W/T/L | p_raw | p_holm |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for p in pairs:
                diff_str = f"{_fmt(p['mean_diff_a_minus_b'], '+.4f')} [{_fmt(p['ci95_lo'], '+.4f')}, {_fmt(p['ci95_hi'], '+.4f')}]"
                wtl_str = f"{p['wins_a']}/{p['ties']}/{p['losses_a']}"
                lines.append(
                    f"| `{p['planner_a']}` | `{p['planner_b']}` | {p['n_common']} | {diff_str} | "
                    f"{wtl_str} | {_fmt(p['p_raw'], '.4g')} | {_fmt(p['p_holm'], '.4g')} |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def render_latex_tables(
    grouped_summaries: dict[tuple[str, str], list[dict[str, Any]]],
    grouped_pairs: dict[tuple[str, str], list[dict[str, Any]]],
) -> str:
    """Emit booktabs IEEEtran-ready LaTeX tables with zero hand-typed numbers."""
    blocks: list[str] = [
        "% Auto-generated by scripts/analyze_final_results.py — DO NOT EDIT NUMBERS BY HAND.",
        "% Requires \\usepackage{booktabs} in IEEEtran preamble.",
        "",
    ]
    for (task, size), rows in sorted(grouped_summaries.items()):
        if not rows:
            continue
        best_fin = max((r["final_reward_mean"] for r in rows if math.isfinite(r["final_reward_mean"])), default=float("nan"))
        best_ncr = max((r["ncr_mean"] for r in rows if math.isfinite(r["ncr_mean"])), default=float("nan"))
        best_dt = min((r["d_T_cm_mean"] for r in rows if math.isfinite(r["d_T_cm_mean"])), default=float("nan"))
        best_eq = min((r["eq_fwd_mean"] for r in rows if math.isfinite(r["eq_fwd_mean"])), default=float("nan"))

        n_set = sorted({r["n_episodes"] for r in rows})
        n_desc = f"n={n_set[0]}" if len(n_set) == 1 else f"n\\in\\{{{','.join(str(x) for x in n_set)}\\}}"
        lbl = f"tab:{task}_{size}".replace("-", "_")

        blocks.extend(
            [
                "\\begin{table*}[t]",
                "  \\centering",
                "  \\footnotesize",
                f"  \\caption{{\\textbf{{Programmatic Summary: \\texttt{{{_tex_escape(task)}}} (\\texttt{{wm-{_tex_escape(size)}}}, ${n_desc}$).}} Best per column in bold. Eq.\\ Fwd $= \\text{{rollouts}} + 2\\times\\text{{backwards}}$; In-Loop (s) measured strictly from raw \\texttt{{t\\_start}}/\\texttt{{t\\_end}} timestamps.}}",
                f"  \\label{{{lbl}}}",
                "  \\begin{tabular}{@{}lrrrrrrrr@{}}",
                "    \\toprule",
                "    Planner & $n$ & Final (med) & NCR & $d_T$ (cm) & Eq.\\ Fwd & Plan (s) & In-Loop (s) & Seq.\\ Calls \\\\",
                "    \\midrule",
            ]
        )

        for r in rows:
            fin_txt = _fmt(r["final_reward_mean"], ".3f")
            if math.isfinite(best_fin) and math.isclose(r["final_reward_mean"], best_fin, abs_tol=1e-9):
                fin_txt = f"\\textbf{{{fin_txt}}}"
            med_txt = _fmt(r["final_reward_median"], ".3f")
            ncr_txt = _fmt(r["ncr_mean"], ".3f")
            if math.isfinite(best_ncr) and math.isclose(r["ncr_mean"], best_ncr, abs_tol=1e-9):
                ncr_txt = f"\\textbf{{{ncr_txt}}}"
            dt_txt = _fmt(r["d_T_cm_mean"], ".2f")
            if math.isfinite(best_dt) and math.isclose(r["d_T_cm_mean"], best_dt, abs_tol=1e-9):
                dt_txt = f"\\textbf{{{dt_txt}}}"
            eq_txt = _fmt(r["eq_fwd_mean"], ",.0f")
            if math.isfinite(best_eq) and math.isclose(r["eq_fwd_mean"], best_eq, abs_tol=1e-9):
                eq_txt = f"\\textbf{{{eq_txt}}}"

            blocks.append(
                f"    \\texttt{{{_tex_escape(r['tag'])}}} & {r['n_episodes']} & {fin_txt}\\,({med_txt}) & "
                f"{ncr_txt} & {dt_txt} & {eq_txt} & {_fmt(r['plan_s_mean'], '.2f')} & "
                f"{_fmt(r['in_loop_s_mean'], '.2f')} & {_fmt(r['seq_calls_mean'], ',.1f')} \\\\"
            )

        blocks.extend(
            [
                "    \\bottomrule",
                "  \\end{tabular}",
                "\\end{table*}",
                "",
            ]
        )

        # Pairwise significance table for primary metric
        primary_metric = TASK_DEFAULT_METRIC.get(task, "final_reward")
        pairs = [p for p in grouped_pairs.get((task, size), []) if p["metric"] == primary_metric]
        if pairs:
            blocks.extend(
                [
                    "\\begin{table}[t]",
                    "  \\centering",
                    "  \\scriptsize",
                    f"  \\caption{{\\textbf{{Paired Wilcoxon + Holm--Bonferroni: \\texttt{{{_tex_escape(task)}}} (\\texttt{{wm-{_tex_escape(size)}}}, \\texttt{{{_tex_escape(primary_metric)}}}).}}}}",
                    f"  \\label{{{lbl}_stats}}",
                    "  \\begin{tabular}{@{}llrrrr@{}}",
                    "    \\toprule",
                    "    Planner A & Planner B & $n$ & $\\Delta$(A$-$B) & W/T/L & $p_{\\text{Holm}}$ \\\\",
                    "    \\midrule",
                ]
            )
            for p in pairs:
                ph = _fmt(p["p_holm"], ".4g")
                if math.isfinite(p["p_holm"]) and p["p_holm"] < 0.05:
                    ph = f"\\textbf{{{ph}}}"
                blocks.append(
                    f"    \\texttt{{{_tex_escape(p['planner_a'])}}} & \\texttt{{{_tex_escape(p['planner_b'])}}} & "
                    f"{p['n_common']} & {_fmt(p['mean_diff_a_minus_b'], '+.3f')} & "
                    f"{p['wins_a']}/{p['ties']}/{p['losses_a']} & {ph} \\\\"
                )
            blocks.extend(
                [
                    "    \\bottomrule",
                    "  \\end{tabular}",
                    "\\end{table}",
                    "",
                ]
            )

    return "\n".join(blocks)


def build_claim_receipts(
    runs: Sequence[PlannerRun],
    summary_rows: Sequence[dict[str, Any]],
    pairwise_records: Sequence[dict[str, Any]],
    warnings_list: Sequence[str],
    root: Path,
) -> dict[str, Any]:
    """Build exact provenance receipts linking every emitted statistic to its raw directories & seeds."""
    run_lookup = {(r.task, r.size, r.tag): r for r in runs}
    summary_receipts: list[dict[str, Any]] = []
    for row in summary_rows:
        pr = run_lookup[(row["task"], row["size"], row["tag"])]
        ep_files = {format_setup_key(k): pr.episodes[k].npz_path for k in sorted(pr.episodes, key=_setup_key_sort)}
        summary_receipts.append(
            {
                "claim_id": f"summary::{row['task']}::{row['size']}::{row['tag']}",
                "task": row["task"],
                "size": row["size"],
                "tag": row["tag"],
                "source_dirs": pr.source_dirs,
                "n_episodes": row["n_episodes"],
                "setup_keys": row["setup_keys"],
                "setup_keys_sha16": row["setup_keys_sha16"],
                "episode_files": ep_files,
                "metrics": {
                    "final_reward_mean": row["final_reward_mean"],
                    "final_reward_median": row["final_reward_median"],
                    "ncr_mean": row["ncr_mean"],
                    "d_T_cm_mean": row["d_T_cm_mean"],
                    "rollouts_mean": row["rollouts_mean"],
                    "backwards_mean": row["backwards_mean"],
                    "eq_fwd_mean": row["eq_fwd_mean"],
                    "plan_s_mean": row["plan_s_mean"],
                    "in_loop_s_mean": row["in_loop_s_mean"],
                    "seq_calls_mean": row["seq_calls_mean"],
                    "hit_boundary_frac_mean": row["hit_boundary_frac_mean"],
                },
            }
        )

    pairwise_receipts: list[dict[str, Any]] = []
    for p in pairwise_records:
        ra = run_lookup[(p["task"], p["size"], p["planner_a"])]
        rb = run_lookup[(p["task"], p["size"], p["planner_b"])]
        pairwise_receipts.append(
            {
                "claim_id": f"pairwise::{p['task']}::{p['size']}::{p['metric']}::{p['planner_a']}_vs_{p['planner_b']}",
                "source_dirs_a": ra.source_dirs,
                "source_dirs_b": rb.source_dirs,
                "n_common": p["n_common"],
                "common_setup_keys": p["common_setup_keys"],
                "pairing_warning": p["pairing_warning"],
                "mean_diff_a_minus_b": p["mean_diff_a_minus_b"],
                "ci95": [p["ci95_lo"], p["ci95_hi"]],
                "wins_ties_losses": [p["wins_a"], p["ties"], p["losses_a"]],
                "p_raw": p["p_raw"],
                "p_holm": p["p_holm"],
            }
        )

    return {
        "root": str(root.resolve()),
        "n_runs": len(runs),
        "pairing_warnings": list(warnings_list),
        "summary_receipts": summary_receipts,
        "pairwise_receipts": pairwise_receipts,
    }


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


# ── Main Orchestrator ───────────────────────────────────────────────────────────────────────────────────


def analyze_directory(
    root: str | Path,
    out_dir: str | Path,
    *,
    tasks_filter: set[str] | None = None,
    tags_filter: list[str] | None = None,
    pool_shards: bool = True,
    setups_dir: str | Path | None = None,
    n_boot: int = 10_000,
    emit_warnings: bool = True,
) -> dict[str, Any]:
    root_p = Path(root)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    setups_p = Path(setups_dir) if setups_dir is not None else (REPO_ROOT / "setups")

    runs = discover_runs(
        root_p,
        tasks_filter=tasks_filter,
        tags_filter=tags_filter,
        pool_shards=pool_shards,
        setups_dir=setups_p,
    )

    by_group: dict[tuple[str, str], list[PlannerRun]] = {}
    for run in runs:
        by_group.setdefault((run.task, run.size), []).append(run)

    grouped_summaries: dict[tuple[str, str], list[dict[str, Any]]] = {}
    grouped_pairs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    all_summary_rows: list[dict[str, Any]] = []
    all_pairwise_records: list[dict[str, Any]] = []
    all_warnings: list[str] = []

    for (task, size), group_runs in sorted(by_group.items()):
        group_runs_sorted = sorted(group_runs, key=lambda r: r.tag)
        s_rows = [summarize_planner_run(r) for r in group_runs_sorted]
        grouped_summaries[(task, size)] = s_rows
        all_summary_rows.extend(s_rows)

        p_recs, g_warns = compute_group_pairwise_stats(
            group_runs_sorted,
            n_boot=n_boot,
            emit_warnings=emit_warnings,
        )
        grouped_pairs[(task, size)] = p_recs
        all_pairwise_records.extend(p_recs)
        all_warnings.extend(g_warns)

    # Emit all 5 artifacts
    md_text = render_markdown_report(grouped_summaries, grouped_pairs, all_warnings)
    (out_p / "summary_tables.md").write_text(md_text, encoding="utf-8")

    write_summary_csv(all_summary_rows, out_p / "summary_metrics.csv")

    pairwise_payload = {
        "root": str(root_p.resolve()),
        "pairing_warnings": all_warnings,
        "comparisons": all_pairwise_records,
    }
    with open(out_p / "pairwise_stats.json", "w", encoding="utf-8") as fh:
        json.dump(_json_sanitize(pairwise_payload), fh, indent=2)

    tex_text = render_latex_tables(grouped_summaries, grouped_pairs)
    (out_p / "tables_generated.tex").write_text(tex_text, encoding="utf-8")

    receipts = build_claim_receipts(runs, all_summary_rows, all_pairwise_records, all_warnings, root_p)
    with open(out_p / "claim_receipts.json", "w", encoding="utf-8") as fh:
        json.dump(_json_sanitize(receipts), fh, indent=2)

    return {
        "n_runs": len(runs),
        "summaries": all_summary_rows,
        "pairwise": all_pairwise_records,
        "pairing_warnings": all_warnings,
        "out_dir": str(out_p.resolve()),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Programmatic RoboJEPA final results analyzer & LaTeX table generator.")
    p.add_argument("--root", required=True, help="Root output directory (suite root or single <task>_paper dir)")
    p.add_argument("--out-dir", default="", help="Output directory for tables/JSON/CSV (default: <root>/analysis)")
    p.add_argument("--tasks", default="", help="Optional comma-separated task filter (reach,objreach,obstacle,push)")
    p.add_argument("--tags", nargs="*", default=None, help="Optional explicit run tags (supports a+b pooling)")
    p.add_argument("--no-pool-shards", action="store_true", help="Do not auto-pool *_shard<i>of<n> directories")
    p.add_argument("--setups-dir", default=str(REPO_ROOT / "setups"), help="Path to setups/<task>.txt directory")
    p.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples for 95%% CIs (default: 10000)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir or str(Path(args.root) / "analysis")
    tasks_filter = {t.strip() for t in args.tasks.replace(",", " ").split() if t.strip()} or None
    res = analyze_directory(
        root=args.root,
        out_dir=out_dir,
        tasks_filter=tasks_filter,
        tags_filter=args.tags,
        pool_shards=not args.no_pool_shards,
        setups_dir=args.setups_dir,
        n_boot=args.n_boot,
        emit_warnings=True,
    )
    print(
        f"[analyze_final_results] Parsed {res['n_runs']} run(s), {len(res['pairwise'])} pairwise test(s), "
        f"{len(res['pairing_warnings'])} pairing warning(s) -> {res['out_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
