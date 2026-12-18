#!/usr/bin/env python3
"""Comprehensive EffAI + OptimRL Hardware Efficiency, Energy & Pareto Telemetry Analyzer.

Ingests:
  1. Wave 0 hardware/precision/compile microbenchmark profiles (`batch_profile.json` written by
     `scripts/profile_predictor_batches.py`) across multiple GPUs/precisions/compile modes
     (e.g., `rtx8000_fp16`, `a100_bf16_dyn`, `a100_fp16_dyn`, `a100_bf16_stat`).
  2. Live GPU telemetry logs (`gpu_telemetry_*.csv` written by
     `nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu --format=csv -l 1`).
  3. Optional Wave 2 closed-loop benchmark summaries (`summary_metrics.csv` written by
     `scripts/analyze_final_results.py`, plus `plan_log.jsonl` episode timestamps via sibling
     `claim_receipts.json` or `--suite-root` for exact timestamp-window energy integration).

Emits (100% programmatic, explicit units, zero fabricated numbers):
  - `effai_hardware_table.csv`           Cross-hardware Wave 0 comparison table
  - `effai_hardware_table.tex`           Booktabs IEEEtran-ready LaTeX tables
  - `effai_telemetry_summary.json`       Full structured summary (profiles, dyn vs stat, telemetry, Pareto)
  - `effai_report_snippet.md`            Publication-ready Markdown summary snippet
  - `effai_pareto_table.csv`             Closed-loop EffAI energy/VRAM/Pareto table (when `--suite-summary` passed)
  - `fig_effai_hardware_saturation.{pdf,png}`  300 DPI multi-hardware ms/candidate + Peak VRAM / OOM Wall figure
  - `fig_effai_pareto_energy_vram.{pdf,png}`   300 DPI 2-panel Pareto frontier figure (when `--suite-summary` passed)

Usage:
  python scripts/analyze_effai_telemetry.py \
      --profiles rtx8000_fp16=outputs/wave0_rtx8000/batch_profile.json \
                 a100_bf16_dyn=outputs/wave0_a100_bf16/batch_profile.json \
                 a100_fp16_dyn=outputs/effai_wave0_a100_fp16/batch_profile.json \
                 a100_bf16_stat=outputs/effai_wave0_a100_bf16_static/batch_profile.json \
      --telemetry-dirs a100_bf16=outputs/wave0_a100_bf16 \
                       wave2_a100=logs/wave2 \
      --suite-summary outputs/wave2_a100_bf16/analysis/summary_metrics.csv \
      --out-dir outputs/effai_analysis
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None
    mlines = None
    plt = None

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import profile_predictor_batches as ppb  # noqa: E402

# ── Constants & Visual Style ────────────────────────────────────────────────────────────────────────────

SIZE_ORDER: tuple[str, ...] = ppb.SIZE_ORDER
SIZE_COLORS: dict[str, str] = dict(ppb.SIZE_COLORS)

INK_DARK = "#0F172A"
INK_MUTED = "#475569"
SPINE_COLOR = "#334155"
GRID_COLOR = "#E2E8F0"
OOM_COLOR = "#B64342"

PLANNER_FAMILY_COLORS: dict[str, str] = {
    "Ray-GN": "#0F4D92",
    "CEM": "#B64342",
    "Classical-GN": "#0891B2",
    "GD/Adam": "#059669",
    "L-BFGS": "#7C3AED",
    "MPPI": "#D97706",
    "CMA-ES": "#DB2777",
    "Other": "#475569",
}

SCALE_MARKERS: dict[str, str] = {
    "22m": "o",
    "50m": "s",
    "100m": "^",
    "300m": "D",
    "1b": "P",
    "2b": "X",
    "4b": "v",
    "8b": "*",
    "unknown": "o",
}

HARDWARE_TABLE_COLUMNS: tuple[str, ...] = (
    "profile",
    "gpu_name",
    "gpu_total_vram_mb",
    "precision",
    "compile_dynamic",
    "size",
    "mode",
    "B_max_fit",
    "B_oom",
    "B_star",
    "B_star_h1",
    "step_ms@B1",
    "step_ms@B8",
    "step_ms@B16",
    "step_ms@B_star",
    "ms_per_sample@B_star",
    "compile_speedup@B1",
    "compile_speedup@B8",
    "compile_speedup@B_star",
    "compile_speedup_same_B_star",
    "vram_mb@B1",
    "vram_mb@B8",
    "vram_mb@B16",
    "vram_mb@B_star",
    "h1_ms_per_rollout@B8",
    "h1_ms_per_rollout@B_star",
    "proj_cem_official_s",
    "proj_cem_official_b16_s",
    "proj_cem_heavy_s",
    "proj_cem_128_s",
    "proj_cem_3_s",
    "proj_ray_gn_s",
    "cem_opt_batch",
    "cem_peak_vram_mb",
    "ray_gn_peak_vram_mb",
    "ray_gn_vram_interpolated",
    "cem_to_raygn_vram_ratio",
    "bstar_to_b8_vram_ratio",
)

PARETO_TABLE_COLUMNS: tuple[str, ...] = (
    "task",
    "size",
    "planner",
    "planner_family",
    "n_episodes",
    "compiled",
    "precision",
    "final_reward_mean",
    "final_reward_std",
    "ncr_mean",
    "d_T_cm_mean",
    "rollouts_mean",
    "eq_fwd_mean",
    "plan_s_mean",
    "in_loop_s_mean",
    "peak_vram_gb",
    "vram_source",
    "power_w_used",
    "energy_j_per_ep",
    "energy_kj_per_ep",
    "in_loop_energy_j_per_ep",
    "mj_per_rollout",
    "mj_per_eq_fwd",
    "reward_per_joule",
    "reward_per_second",
    "ncr_per_joule",
    "ncr_per_second",
    "energy_method",
    "telemetry_source",
    "n_episodes_window_matched",
    "window_overlap_frac_mean",
    "is_pareto_time",
    "is_pareto_energy",
    "is_pareto_vram",
    "is_pareto_time_task",
    "is_pareto_energy_task",
    "is_pareto_vram_task",
)

SUBDIR_SETUP_RE = re.compile(r"^s(?P<scene>\d+)_(?P<seed>\d+)$")
SHARD_SUFFIX_RE = re.compile(r"^(?P<base>.+)_shard(?P<idx>\d+)of(?P<total>\d+)$")
UNIT_SUFFIX_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z%°/]*)\s*$"
)
TZ_OFFSET_RE = re.compile(r"^([+-])(\d{1,2})(?::?(\d{2}))?$")


# ── Pure Utilities ──────────────────────────────────────────────────────────────────────────────────────


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt(val: Any, spec: str = ".2f", dash: str = "---") -> str:
    if not _is_finite(val):
        return dash
    return format(float(val), spec)


def _fmt_x(val: Any, spec: str = ".2f", dash: str = "---") -> str:
    if not _is_finite(val):
        return dash
    return f"{format(float(val), spec)}x"


def _fmt_int(val: Any, dash: str = "---") -> str:
    if not _is_finite(val):
        return dash
    return str(int(round(float(val))))


def _tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _parse_bool_flag(val: Any) -> bool | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return bool(int(val))
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    return None


def _size_sort_key(size: str) -> tuple[int, str]:
    s = str(size).lower()
    return (SIZE_ORDER.index(s) if s in SIZE_ORDER else 999, s)


def _parse_label_path(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        label = label.strip()
        path = Path(raw_path.strip())
        if not label:
            raise ValueError(f"Empty label in specification {spec!r}")
        return label, path
    path = Path(spec.strip())
    label = path.parent.name if path.is_file() and path.stem == "batch_profile" else path.stem
    return label or "default", path


def _resolve_tz(tz: str | datetime.tzinfo | None) -> datetime.tzinfo | None:
    """Resolve timezone specification ('local', 'UTC', '+02:00', '-4', IANA name, or tzinfo)."""
    if tz is None or tz == "local":
        return None
    if isinstance(tz, datetime.tzinfo):
        return tz
    s = str(tz).strip()
    if not s or s.lower() == "local":
        return None
    if s.upper() in ("UTC", "Z", "GMT"):
        return datetime.timezone.utc
    m = TZ_OFFSET_RE.match(s)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        hours = int(m.group(2))
        mins = int(m.group(3) or "0")
        return datetime.timezone(datetime.timedelta(seconds=sign * (hours * 3600 + mins * 60)))
    return ZoneInfo(s)


def _classify_planner_family(tag: str) -> str:
    low = tag.lower()
    if "ray_gn" in low or "ray-gn" in low or "raygn" in low:
        return "Ray-GN"
    if "cem" in low:
        return "CEM"
    if "gn_classical" in low or "classical_gn" in low or "gn_fd" in low or "gauss" in low or re.search(r"(^|_)gn($|_)", low):
        return "Classical-GN"
    if "lbfgs" in low or "l-bfgs" in low:
        return "L-BFGS"
    if "mppi" in low:
        return "MPPI"
    if "cma" in low:
        return "CMA-ES"
    if "adam" in low or re.search(r"(^|_)gd($|_)", low):
        return "GD/Adam"
    return "Other"


# ── GPU Telemetry CSV Parser & Exact Trapezoidal Integration ────────────────────────────────────────────


@dataclass
class GpuTelemetryTrace:
    """Cleaned single-GPU time series parsed from an `nvidia-smi --format=csv` log."""

    source_path: str
    gpu_index: int
    gpu_name: str
    vram_total_mib: float
    timestamps_s: np.ndarray  # Unix epoch seconds, ascending
    util_gpu_pct: np.ndarray
    util_mem_pct: np.ndarray
    mem_used_mib: np.ndarray
    power_w: np.ndarray
    clock_sm_mhz: np.ndarray
    temp_c: np.ndarray


def _normalize_smi_header(raw_header: str) -> str:
    cleaned = re.sub(r"\[.*?\]", "", raw_header).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    mapping = {
        "timestamp": "timestamp",
        "index": "index",
        "name": "name",
        "utilization.gpu": "util_gpu_pct",
        "utilization.memory": "util_mem_pct",
        "memory.used": "mem_used_mib",
        "memory.total": "mem_total_mib",
        "power.draw": "power_w",
        "power.draw.instant": "power_w",
        "power.draw.average": "power_w",
        "clocks.current.sm": "clock_sm_mhz",
        "clocks.sm": "clock_sm_mhz",
        "temperature.gpu": "temp_c",
    }
    return mapping.get(cleaned, cleaned)


def _parse_smi_float(raw: str | None, *, kind: str = "generic") -> float:
    """Parse an nvidia-smi numeric field, stripping units (` W`, ` MiB`, ` %`, ` MHz`, etc.)."""
    if raw is None:
        return float("nan")
    s = raw.strip()
    if not s:
        return float("nan")
    low = s.lower()
    if "n/a" in low or "not supported" in low or "unknown" in low or "error" in low:
        return float("nan")
    m = UNIT_SUFFIX_RE.match(s)
    if not m:
        return float("nan")
    val = float(m.group(1))
    unit = m.group(2).lower()
    if kind == "memory":
        if unit in ("gib", "gb"):
            val *= 1024.0
        elif unit in ("kib", "kb"):
            val /= 1024.0
    elif kind == "power":
        if unit == "mw":
            val /= 1000.0
        elif unit == "kw":
            val *= 1000.0
    elif kind == "clock":
        if unit == "ghz":
            val *= 1000.0
    return val


def _parse_smi_timestamp(raw: str, tzinfo: datetime.tzinfo | None = None) -> float:
    """Parse an nvidia-smi timestamp (`YYYY/MM/DD HH:MM:SS.fff` or ISO-8601) into Unix epoch seconds."""
    s = raw.strip()
    if not s:
        raise ValueError("Empty timestamp")
    # Fast path for numeric epoch timestamps
    if re.match(r"^\d+(?:\.\d+)?$", s):
        return float(s)
    for fmt in (
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            dt = datetime.datetime.strptime(s, fmt)
            if tzinfo is not None:
                dt = dt.replace(tzinfo=tzinfo)
                return dt.timestamp()
            return dt.astimezone().timestamp()
        except ValueError:
            continue
    # ISO-8601 fallback (handles trailing Z or explicit offsets)
    iso_s = s[:-1] + "+00:00" if s.endswith("Z") else s
    dt = datetime.datetime.fromisoformat(iso_s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tzinfo) if tzinfo is not None else dt.astimezone()
    return dt.timestamp()


def _trapezoid_node_weights(ts: np.ndarray) -> np.ndarray:
    """Exact trapezoidal quadrature node weights w_i so sum(w_i * P_i) == trapezoid(P, ts)."""
    n = ts.size
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    dt = np.diff(ts)
    dt = np.maximum(dt, 0.0)
    w = np.zeros(n, dtype=np.float64)
    w[0] = 0.5 * dt[0]
    w[-1] = 0.5 * dt[-1]
    if n > 2:
        w[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    return w


def _trapezoid_energy_finite(ts: np.ndarray, power_w: np.ndarray) -> float:
    """Exact trapezoidal energy (Joules) over consecutive finite power samples."""
    mask = np.isfinite(ts) & np.isfinite(power_w)
    t_ok = ts[mask]
    p_ok = power_w[mask]
    if t_ok.size < 2:
        return 0.0
    dt = np.maximum(np.diff(t_ok), 0.0)
    return float(np.sum(0.5 * (p_ok[:-1] + p_ok[1:]) * dt))


def parse_nvidia_smi_traces(
    csv_path: str | Path,
    *,
    gpu_index: int | None = None,
    tz: str | datetime.tzinfo | None = "local",
) -> tuple[dict[int, GpuTelemetryTrace], int]:
    """Parse an `nvidia-smi --format=csv` file into per-GPU sorted `GpuTelemetryTrace` objects."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"Telemetry CSV not found: {p}")

    tzinfo = _resolve_tz(tz)
    buckets: dict[int, dict[str, list[Any]]] = {}
    gpu_names: dict[int, str] = {}
    vram_totals: dict[int, list[float]] = {}
    n_malformed = 0

    col_idx: dict[str, int] = {}
    min_cols = 0

    with open(p, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or all(not c.strip() for c in row):
                continue
            first_norm = _normalize_smi_header(row[0])
            # Detect header (including repeated headers in concatenated logs)
            if first_norm == "timestamp" and any(
                _normalize_smi_header(c) in ("power_w", "util_gpu_pct", "mem_used_mib", "index")
                for c in row[1:]
            ):
                col_idx = {_normalize_smi_header(c): i for i, c in enumerate(row)}
                min_cols = len(row)
                continue

            if not col_idx:
                n_malformed += 1
                continue

            if len(row) < min_cols:
                # Truncated line (common when `nvidia-smi -l 1` is killed at job exit)
                n_malformed += 1
                continue

            try:
                ts_val = _parse_smi_timestamp(row[col_idx["timestamp"]], tzinfo=tzinfo)
            except (ValueError, KeyError):
                n_malformed += 1
                continue

            idx_val = 0
            if "index" in col_idx:
                raw_idx = row[col_idx["index"]].strip()
                try:
                    idx_val = int(raw_idx)
                except ValueError:
                    n_malformed += 1
                    continue

            if gpu_index is not None and idx_val != int(gpu_index):
                continue

            if "name" in col_idx and idx_val not in gpu_names:
                nm = row[col_idx["name"]].strip()
                if nm:
                    gpu_names[idx_val] = nm

            util_gpu = _parse_smi_float(row[col_idx["util_gpu_pct"]], kind="pct") if "util_gpu_pct" in col_idx else float("nan")
            util_mem = _parse_smi_float(row[col_idx["util_mem_pct"]], kind="pct") if "util_mem_pct" in col_idx else float("nan")
            mem_used = _parse_smi_float(row[col_idx["mem_used_mib"]], kind="memory") if "mem_used_mib" in col_idx else float("nan")
            mem_tot = _parse_smi_float(row[col_idx["mem_total_mib"]], kind="memory") if "mem_total_mib" in col_idx else float("nan")
            power = _parse_smi_float(row[col_idx["power_w"]], kind="power") if "power_w" in col_idx else float("nan")
            clk_sm = _parse_smi_float(row[col_idx["clock_sm_mhz"]], kind="clock") if "clock_sm_mhz" in col_idx else float("nan")
            temp = _parse_smi_float(row[col_idx["temp_c"]], kind="temp") if "temp_c" in col_idx else float("nan")

            if math.isfinite(mem_tot) and mem_tot > 0:
                vram_totals.setdefault(idx_val, []).append(mem_tot)

            b = buckets.setdefault(
                idx_val,
                {
                    "ts": [],
                    "util_gpu": [],
                    "util_mem": [],
                    "mem_used": [],
                    "power": [],
                    "clk_sm": [],
                    "temp": [],
                },
            )
            b["ts"].append(ts_val)
            b["util_gpu"].append(util_gpu)
            b["util_mem"].append(util_mem)
            b["mem_used"].append(mem_used)
            b["power"].append(power)
            b["clk_sm"].append(clk_sm)
            b["temp"].append(temp)

    traces: dict[int, GpuTelemetryTrace] = {}
    for gidx in sorted(buckets.keys()):
        b = buckets[gidx]
        ts_arr = np.asarray(b["ts"], dtype=np.float64)
        order = np.argsort(ts_arr, kind="mergesort")
        tot_list = vram_totals.get(gidx, [])
        vram_total = float(np.median(tot_list)) if tot_list else float("nan")
        traces[gidx] = GpuTelemetryTrace(
            source_path=str(p.resolve()),
            gpu_index=gidx,
            gpu_name=gpu_names.get(gidx, f"GPU-{gidx}"),
            vram_total_mib=vram_total,
            timestamps_s=ts_arr[order],
            util_gpu_pct=np.asarray(b["util_gpu"], dtype=np.float64)[order],
            util_mem_pct=np.asarray(b["util_mem"], dtype=np.float64)[order],
            mem_used_mib=np.asarray(b["mem_used"], dtype=np.float64)[order],
            power_w=np.asarray(b["power"], dtype=np.float64)[order],
            clock_sm_mhz=np.asarray(b["clk_sm"], dtype=np.float64)[order],
            temp_c=np.asarray(b["temp"], dtype=np.float64)[order],
        )

    return traces, n_malformed


def summarize_telemetry_trace(
    trace: GpuTelemetryTrace,
    *,
    active_util_pct: float = 5.0,
    idle_power_threshold_w: float | None = None,
) -> dict[str, Any]:
    """Compute exact power, energy (trapezoidal), utilization, VRAM, and thermal stats for one GPU trace."""
    ts = trace.timestamps_s
    n = int(ts.size)
    if n == 0:
        return {
            "gpu_index": trace.gpu_index,
            "gpu_name": trace.gpu_name,
            "n_samples_total": 0,
            "n_samples_active": 0,
            "t_start_epoch": float("nan"),
            "t_end_epoch": float("nan"),
            "duration_s": 0.0,
            "active_duration_s": 0.0,
            "idle_power_w": float("nan"),
            "idle_power_threshold_w": float("nan"),
            "active_mean_power_w": float("nan"),
            "active_p95_power_w": float("nan"),
            "peak_power_w": float("nan"),
            "total_energy_j": 0.0,
            "active_energy_j": 0.0,
            "mean_sm_util_pct": float("nan"),
            "p95_sm_util_pct": float("nan"),
            "mean_mem_util_pct": float("nan"),
            "all_mean_sm_util_pct": float("nan"),
            "all_mean_mem_util_pct": float("nan"),
            "peak_vram_mib": float("nan"),
            "vram_total_mib": trace.vram_total_mib,
            "peak_vram_pct": float("nan"),
            "peak_temp_c": float("nan"),
            "mean_sm_clock_mhz": float("nan"),
            "peak_sm_clock_mhz": float("nan"),
        }

    power = trace.power_w
    util_gpu = trace.util_gpu_pct
    util_mem = trace.util_mem_pct
    mem_used = trace.mem_used_mib
    clk_sm = trace.clock_sm_mhz
    temp = trace.temp_c

    fin_power = power[np.isfinite(power)]
    idle_power_w = float(np.percentile(fin_power, 10)) if fin_power.size > 0 else float("nan")
    if idle_power_threshold_w is not None:
        idle_thresh = float(idle_power_threshold_w)
    elif math.isfinite(idle_power_w):
        idle_thresh = idle_power_w + max(15.0, 0.15 * idle_power_w)
    else:
        idle_thresh = float("inf")

    util_active = np.isfinite(util_gpu) & (util_gpu >= float(active_util_pct))
    power_active = np.isfinite(power) & (power >= idle_thresh)
    active_mask = util_active | power_active

    duration_s = float(max(0.0, ts[-1] - ts[0])) if n >= 2 else 0.0
    total_energy_j = _trapezoid_energy_finite(ts, power)

    # Exact node-weight trapezoidal decomposition: sum(w) == duration_s, sum(w * P) == total_energy_j
    weights = _trapezoid_node_weights(ts)
    active_duration_s = float(np.sum(weights[active_mask])) if n >= 2 else 0.0

    # Active energy via node weights on the finite-power grid (guarantees active_energy_j <= total_energy_j)
    fin_p_mask = np.isfinite(power)
    if int(np.sum(fin_p_mask)) >= 2:
        w_p = _trapezoid_node_weights(ts[fin_p_mask])
        act_on_p = active_mask[fin_p_mask]
        active_energy_j = float(np.sum(w_p[act_on_p] * power[fin_p_mask][act_on_p]))
        active_p_dur = float(np.sum(w_p[act_on_p]))
    else:
        active_energy_j = 0.0
        active_p_dur = 0.0

    act_power = power[active_mask & np.isfinite(power)]
    if active_p_dur > 0.0:
        active_mean_power_w = active_energy_j / active_p_dur
    elif act_power.size > 0:
        active_mean_power_w = float(np.mean(act_power))
    else:
        active_mean_power_w = float("nan")

    active_p95_power_w = float(np.percentile(act_power, 95)) if act_power.size > 0 else float("nan")
    peak_power_w = float(np.max(fin_power)) if fin_power.size > 0 else float("nan")

    act_sm = util_gpu[active_mask & np.isfinite(util_gpu)]
    act_mem = util_mem[active_mask & np.isfinite(util_mem)]
    all_sm = util_gpu[np.isfinite(util_gpu)]
    all_mem = util_mem[np.isfinite(util_mem)]
    act_clk = clk_sm[active_mask & np.isfinite(clk_sm)]
    all_clk = clk_sm[np.isfinite(clk_sm)]

    fin_vram = mem_used[np.isfinite(mem_used)]
    peak_vram_mib = float(np.max(fin_vram)) if fin_vram.size > 0 else float("nan")
    vram_total_mib = float(trace.vram_total_mib) if math.isfinite(trace.vram_total_mib) else float("nan")
    peak_vram_pct = (
        100.0 * peak_vram_mib / vram_total_mib
        if (math.isfinite(peak_vram_mib) and math.isfinite(vram_total_mib) and vram_total_mib > 0.0)
        else float("nan")
    )

    fin_temp = temp[np.isfinite(temp)]
    peak_temp_c = float(np.max(fin_temp)) if fin_temp.size > 0 else float("nan")

    return {
        "gpu_index": int(trace.gpu_index),
        "gpu_name": trace.gpu_name,
        "n_samples_total": n,
        "n_samples_active": int(np.sum(active_mask)),
        "t_start_epoch": float(ts[0]),
        "t_end_epoch": float(ts[-1]),
        "duration_s": round(duration_s, 4),
        "active_duration_s": round(active_duration_s, 4),
        "idle_power_w": round(idle_power_w, 3) if math.isfinite(idle_power_w) else float("nan"),
        "idle_power_threshold_w": round(idle_thresh, 3) if math.isfinite(idle_thresh) else float("nan"),
        "active_mean_power_w": round(active_mean_power_w, 3) if math.isfinite(active_mean_power_w) else float("nan"),
        "active_p95_power_w": round(active_p95_power_w, 3) if math.isfinite(active_p95_power_w) else float("nan"),
        "peak_power_w": round(peak_power_w, 3) if math.isfinite(peak_power_w) else float("nan"),
        "total_energy_j": round(total_energy_j, 3),
        "active_energy_j": round(active_energy_j, 3),
        "mean_sm_util_pct": round(float(np.mean(act_sm)), 2) if act_sm.size > 0 else float("nan"),
        "p95_sm_util_pct": round(float(np.percentile(act_sm, 95)), 2) if act_sm.size > 0 else float("nan"),
        "mean_mem_util_pct": round(float(np.mean(act_mem)), 2) if act_mem.size > 0 else float("nan"),
        "all_mean_sm_util_pct": round(float(np.mean(all_sm)), 2) if all_sm.size > 0 else float("nan"),
        "all_mean_mem_util_pct": round(float(np.mean(all_mem)), 2) if all_mem.size > 0 else float("nan"),
        "peak_vram_mib": round(peak_vram_mib, 2) if math.isfinite(peak_vram_mib) else float("nan"),
        "vram_total_mib": round(vram_total_mib, 2) if math.isfinite(vram_total_mib) else float("nan"),
        "peak_vram_pct": round(peak_vram_pct, 2) if math.isfinite(peak_vram_pct) else float("nan"),
        "peak_temp_c": round(peak_temp_c, 2) if math.isfinite(peak_temp_c) else float("nan"),
        "mean_sm_clock_mhz": round(float(np.mean(act_clk)), 1) if act_clk.size > 0 else float("nan"),
        "peak_sm_clock_mhz": round(float(np.max(all_clk)), 1) if all_clk.size > 0 else float("nan"),
    }


def _aggregate_trace_summaries(
    trace_pairs: list[tuple[GpuTelemetryTrace, dict[str, Any]]],
    *,
    active_util_pct: float = 5.0,
    idle_power_threshold_w: float | None = None,
) -> dict[str, Any]:
    """Aggregate per-GPU / per-file summaries without EVER interpolating across separate files or GPUs."""
    if not trace_pairs:
        return {
            "n_gpus": 0,
            "gpu_indices": [],
            "gpu_names": [],
            "n_samples_total": 0,
            "n_samples_active": 0,
            "t_start_epoch": float("nan"),
            "t_end_epoch": float("nan"),
            "duration_s": 0.0,
            "active_duration_s": 0.0,
            "active_gpu_seconds": 0.0,
            "idle_power_w": float("nan"),
            "idle_power_threshold_w": float("nan"),
            "active_mean_power_w": float("nan"),
            "active_p95_power_w": float("nan"),
            "peak_power_w": float("nan"),
            "total_energy_j": 0.0,
            "active_energy_j": 0.0,
            "mean_sm_util_pct": float("nan"),
            "p95_sm_util_pct": float("nan"),
            "mean_mem_util_pct": float("nan"),
            "all_mean_sm_util_pct": float("nan"),
            "all_mean_mem_util_pct": float("nan"),
            "peak_vram_mib": float("nan"),
            "vram_total_mib": float("nan"),
            "peak_vram_pct": float("nan"),
            "peak_temp_c": float("nan"),
            "mean_sm_clock_mhz": float("nan"),
            "peak_sm_clock_mhz": float("nan"),
        }

    # Exact fast-path for a single trace (preserves every single number identically)
    if len(trace_pairs) == 1:
        tr, s = trace_pairs[0]
        return {
            "n_gpus": 1,
            "gpu_indices": [tr.gpu_index],
            "gpu_names": [tr.gpu_name],
            "active_gpu_seconds": s["active_duration_s"],
            **{k: v for k, v in s.items() if k not in ("gpu_index", "gpu_name")},
        }

    # Group per source_path so multi-GPU ticks in the same file share wall duration cleanly
    by_file: dict[str, list[dict[str, Any]]] = {}
    for tr, s in trace_pairs:
        by_file.setdefault(tr.source_path, []).append(s)

    wall_duration_s = sum(max(x["duration_s"] for x in items) for items in by_file.values())
    wall_active_s = sum(max(x["active_duration_s"] for x in items) for items in by_file.values())
    active_gpu_seconds = sum(s["active_duration_s"] for _, s in trace_pairs)

    total_energy_j = sum(s["total_energy_j"] for _, s in trace_pairs)
    active_energy_j = sum(s["active_energy_j"] for _, s in trace_pairs)

    all_powers: list[np.ndarray] = []
    act_powers: list[np.ndarray] = []
    act_sm: list[np.ndarray] = []
    act_mem: list[np.ndarray] = []
    all_sm: list[np.ndarray] = []
    all_mem: list[np.ndarray] = []
    act_clk: list[np.ndarray] = []
    all_clk: list[np.ndarray] = []

    for tr, s in trace_pairs:
        p = tr.power_w
        fp = p[np.isfinite(p)]
        if fp.size:
            all_powers.append(fp)
        thresh = s["idle_power_threshold_w"]
        if not _is_finite(thresh):
            thresh = float("inf")
        act = (np.isfinite(tr.util_gpu_pct) & (tr.util_gpu_pct >= float(active_util_pct))) | (
            np.isfinite(p) & (p >= float(thresh))
        )
        ap = p[act & np.isfinite(p)]
        if ap.size:
            act_powers.append(ap)
        asm = tr.util_gpu_pct[act & np.isfinite(tr.util_gpu_pct)]
        if asm.size:
            act_sm.append(asm)
        amem = tr.util_mem_pct[act & np.isfinite(tr.util_mem_pct)]
        if amem.size:
            act_mem.append(amem)
        fsm = tr.util_gpu_pct[np.isfinite(tr.util_gpu_pct)]
        if fsm.size:
            all_sm.append(fsm)
        fmem = tr.util_mem_pct[np.isfinite(tr.util_mem_pct)]
        if fmem.size:
            all_mem.append(fmem)
        aclk = tr.clock_sm_mhz[act & np.isfinite(tr.clock_sm_mhz)]
        if aclk.size:
            act_clk.append(aclk)
        fclk = tr.clock_sm_mhz[np.isfinite(tr.clock_sm_mhz)]
        if fclk.size:
            all_clk.append(fclk)

    cat_all_p = np.concatenate(all_powers) if all_powers else np.array([], dtype=np.float64)
    cat_act_p = np.concatenate(act_powers) if act_powers else np.array([], dtype=np.float64)
    cat_act_sm = np.concatenate(act_sm) if act_sm else np.array([], dtype=np.float64)
    cat_act_mem = np.concatenate(act_mem) if act_mem else np.array([], dtype=np.float64)
    cat_all_sm = np.concatenate(all_sm) if all_sm else np.array([], dtype=np.float64)
    cat_all_mem = np.concatenate(all_mem) if all_mem else np.array([], dtype=np.float64)
    cat_act_clk = np.concatenate(act_clk) if act_clk else np.array([], dtype=np.float64)
    cat_all_clk = np.concatenate(all_clk) if all_clk else np.array([], dtype=np.float64)

    idle_power_w = float(np.percentile(cat_all_p, 10)) if cat_all_p.size else float("nan")
    if idle_power_threshold_w is not None:
        idle_thresh = float(idle_power_threshold_w)
    elif math.isfinite(idle_power_w):
        idle_thresh = idle_power_w + max(15.0, 0.15 * idle_power_w)
    else:
        idle_thresh = float("nan")

    # Single-GPU time-weighted active mean power: total active GPU-Joules / active GPU-seconds
    if active_gpu_seconds > 0.0:
        active_mean_power_w = active_energy_j / active_gpu_seconds
    elif cat_act_p.size:
        active_mean_power_w = float(np.mean(cat_act_p))
    else:
        active_mean_power_w = float("nan")

    peak_vrams = [s["peak_vram_mib"] for _, s in trace_pairs if _is_finite(s["peak_vram_mib"])]
    tot_vrams = [s["vram_total_mib"] for _, s in trace_pairs if _is_finite(s["vram_total_mib"])]
    peak_temps = [s["peak_temp_c"] for _, s in trace_pairs if _is_finite(s["peak_temp_c"])]
    peak_powers = [s["peak_power_w"] for _, s in trace_pairs if _is_finite(s["peak_power_w"])]
    t_starts = [s["t_start_epoch"] for _, s in trace_pairs if _is_finite(s["t_start_epoch"])]
    t_ends = [s["t_end_epoch"] for _, s in trace_pairs if _is_finite(s["t_end_epoch"])]

    peak_vram_mib = max(peak_vrams) if peak_vrams else float("nan")
    vram_total_mib = max(tot_vrams) if tot_vrams else float("nan")
    peak_vram_pct = (
        100.0 * peak_vram_mib / vram_total_mib
        if (math.isfinite(peak_vram_mib) and math.isfinite(vram_total_mib) and vram_total_mib > 0.0)
        else float("nan")
    )

    gpu_indices = sorted({tr.gpu_index for tr, _ in trace_pairs})
    gpu_names = sorted({tr.gpu_name for tr, _ in trace_pairs})

    return {
        "n_gpus": len(gpu_indices),
        "gpu_indices": gpu_indices,
        "gpu_names": gpu_names,
        "n_samples_total": sum(s["n_samples_total"] for _, s in trace_pairs),
        "n_samples_active": sum(s["n_samples_active"] for _, s in trace_pairs),
        "t_start_epoch": min(t_starts) if t_starts else float("nan"),
        "t_end_epoch": max(t_ends) if t_ends else float("nan"),
        "duration_s": round(wall_duration_s, 4),
        "active_duration_s": round(wall_active_s, 4),
        "active_gpu_seconds": round(active_gpu_seconds, 4),
        "idle_power_w": round(idle_power_w, 3) if math.isfinite(idle_power_w) else float("nan"),
        "idle_power_threshold_w": round(idle_thresh, 3) if math.isfinite(idle_thresh) else float("nan"),
        "active_mean_power_w": round(active_mean_power_w, 3) if math.isfinite(active_mean_power_w) else float("nan"),
        "active_p95_power_w": round(float(np.percentile(cat_act_p, 95)), 3) if cat_act_p.size else float("nan"),
        "peak_power_w": round(max(peak_powers), 3) if peak_powers else float("nan"),
        "total_energy_j": round(total_energy_j, 3),
        "active_energy_j": round(active_energy_j, 3),
        "mean_sm_util_pct": round(float(np.mean(cat_act_sm)), 2) if cat_act_sm.size else float("nan"),
        "p95_sm_util_pct": round(float(np.percentile(cat_act_sm, 95)), 2) if cat_act_sm.size else float("nan"),
        "mean_mem_util_pct": round(float(np.mean(cat_act_mem)), 2) if cat_act_mem.size else float("nan"),
        "all_mean_sm_util_pct": round(float(np.mean(cat_all_sm)), 2) if cat_all_sm.size else float("nan"),
        "all_mean_mem_util_pct": round(float(np.mean(cat_all_mem)), 2) if cat_all_mem.size else float("nan"),
        "peak_vram_mib": round(peak_vram_mib, 2) if math.isfinite(peak_vram_mib) else float("nan"),
        "vram_total_mib": round(vram_total_mib, 2) if math.isfinite(vram_total_mib) else float("nan"),
        "peak_vram_pct": round(peak_vram_pct, 2) if math.isfinite(peak_vram_pct) else float("nan"),
        "peak_temp_c": round(max(peak_temps), 2) if peak_temps else float("nan"),
        "mean_sm_clock_mhz": round(float(np.mean(cat_act_clk)), 1) if cat_act_clk.size else float("nan"),
        "peak_sm_clock_mhz": round(float(np.max(cat_all_clk)), 1) if cat_all_clk.size else float("nan"),
    }


def parse_nvidia_smi_csv(
    csv_path: str | Path,
    *,
    gpu_index: int | None = None,
    tz: str | datetime.tzinfo | None = "local",
    active_util_pct: float = 5.0,
    idle_power_threshold_w: float | None = None,
) -> dict[str, Any]:
    """Parse one `nvidia-smi --format=csv` telemetry file and return exact power, energy, util & VRAM stats."""
    traces, n_malformed = parse_nvidia_smi_traces(csv_path, gpu_index=gpu_index, tz=tz)
    per_gpu: dict[int, dict[str, Any]] = {}
    pairs: list[tuple[GpuTelemetryTrace, dict[str, Any]]] = []
    for gidx, tr in sorted(traces.items()):
        s = summarize_telemetry_trace(
            tr,
            active_util_pct=active_util_pct,
            idle_power_threshold_w=idle_power_threshold_w,
        )
        per_gpu[gidx] = s
        pairs.append((tr, s))

    agg = _aggregate_trace_summaries(
        pairs,
        active_util_pct=active_util_pct,
        idle_power_threshold_w=idle_power_threshold_w,
    )
    return {
        "source_path": str(Path(csv_path).resolve()),
        "n_malformed_rows": n_malformed,
        "active_util_threshold_pct": float(active_util_pct),
        **agg,
        "per_gpu": per_gpu,
    }


def load_telemetry_directory(
    dir_or_file: str | Path,
    *,
    label: str,
    gpu_index: int | None = None,
    tz: str | datetime.tzinfo | None = "local",
    active_util_pct: float = 5.0,
    idle_power_threshold_w: float | None = None,
) -> tuple[dict[str, Any], list[GpuTelemetryTrace]]:
    """Walk `gpu_telemetry_*.csv` inside `dir_or_file` (or parse a direct CSV) and aggregate cleanly."""
    p = Path(dir_or_file)
    if p.is_file():
        csv_files = [p]
    elif p.is_dir():
        csv_files = sorted(p.rglob("gpu_telemetry_*.csv"))
        if not csv_files:
            # Fallback if directory contains direct nvidia-smi CSVs named differently
            csv_files = sorted(p.glob("*telemetry*.csv"))
    else:
        raise FileNotFoundError(f"Telemetry path not found: {p}")

    file_summaries: list[dict[str, Any]] = []
    all_pairs: list[tuple[GpuTelemetryTrace, dict[str, Any]]] = []
    all_traces: list[GpuTelemetryTrace] = []
    total_malformed = 0

    for fp in csv_files:
        traces, n_mal = parse_nvidia_smi_traces(fp, gpu_index=gpu_index, tz=tz)
        total_malformed += n_mal
        file_pairs: list[tuple[GpuTelemetryTrace, dict[str, Any]]] = []
        per_gpu: dict[int, dict[str, Any]] = {}
        for gidx, tr in sorted(traces.items()):
            s = summarize_telemetry_trace(
                tr,
                active_util_pct=active_util_pct,
                idle_power_threshold_w=idle_power_threshold_w,
            )
            per_gpu[gidx] = s
            file_pairs.append((tr, s))
            all_pairs.append((tr, s))
            all_traces.append(tr)
        f_agg = _aggregate_trace_summaries(
            file_pairs,
            active_util_pct=active_util_pct,
            idle_power_threshold_w=idle_power_threshold_w,
        )
        file_summaries.append(
            {
                "source_path": str(fp.resolve()),
                "n_malformed_rows": n_mal,
                **f_agg,
                "per_gpu": per_gpu,
            }
        )

    dir_agg = _aggregate_trace_summaries(
        all_pairs,
        active_util_pct=active_util_pct,
        idle_power_threshold_w=idle_power_threshold_w,
    )
    summary = {
        "label": label,
        "root": str(p.resolve()),
        "n_files": len(csv_files),
        "n_malformed_rows": total_malformed,
        "active_util_threshold_pct": float(active_util_pct),
        **dir_agg,
        "files": file_summaries,
    }
    return summary, all_traces


def integrate_power_window(
    trace: GpuTelemetryTrace,
    t_start: float,
    t_end: float,
    *,
    min_overlap_frac: float = 0.80,
) -> dict[str, Any]:
    """Exact piecewise-linear trapezoidal power integration of `trace` over `[t_start, t_end]`."""
    win_dur = float(t_end) - float(t_start)
    if win_dur <= 0.0 or trace.timestamps_s.size < 2:
        return {
            "overlaps": False,
            "sufficient_overlap": False,
            "overlap_frac": 0.0,
            "overlap_duration_s": 0.0,
            "window_duration_s": max(0.0, win_dur),
            "energy_j": float("nan"),
            "mean_power_w": float("nan"),
            "peak_power_w": float("nan"),
            "peak_vram_mib": float("nan"),
            "n_interior_samples": 0,
        }

    fin_p = np.isfinite(trace.timestamps_s) & np.isfinite(trace.power_w)
    ts = trace.timestamps_s[fin_p]
    pw = trace.power_w[fin_p]
    if ts.size < 2:
        return {
            "overlaps": False,
            "sufficient_overlap": False,
            "overlap_frac": 0.0,
            "overlap_duration_s": 0.0,
            "window_duration_s": win_dur,
            "energy_j": float("nan"),
            "mean_power_w": float("nan"),
            "peak_power_w": float("nan"),
            "peak_vram_mib": float("nan"),
            "n_interior_samples": 0,
        }

    c_start = max(float(t_start), float(ts[0]))
    c_end = min(float(t_end), float(ts[-1]))
    overlap_dur = max(0.0, c_end - c_start)
    overlap_frac = overlap_dur / win_dur
    if overlap_dur <= 0.0:
        return {
            "overlaps": False,
            "sufficient_overlap": False,
            "overlap_frac": 0.0,
            "overlap_duration_s": 0.0,
            "window_duration_s": win_dur,
            "energy_j": float("nan"),
            "mean_power_w": float("nan"),
            "peak_power_w": float("nan"),
            "peak_vram_mib": float("nan"),
            "n_interior_samples": 0,
        }

    # Linearly interpolate exact endpoints & include every interior telemetry sample
    p_start = float(np.interp(c_start, ts, pw))
    p_end = float(np.interp(c_end, ts, pw))
    lo_idx = int(np.searchsorted(ts, c_start, side="right"))
    hi_idx = int(np.searchsorted(ts, c_end, side="left"))
    xs = np.concatenate(([c_start], ts[lo_idx:hi_idx], [c_end]))
    ys = np.concatenate(([p_start], pw[lo_idx:hi_idx], [p_end]))
    dt = np.maximum(np.diff(xs), 0.0)
    energy_j = float(np.sum(0.5 * (ys[:-1] + ys[1:]) * dt))
    mean_power_w = energy_j / overlap_dur
    peak_power_w = float(np.max(ys))

    # Peak VRAM inside window (interior + interpolated boundary values)
    fin_v = np.isfinite(trace.timestamps_s) & np.isfinite(trace.mem_used_mib)
    peak_vram = float("nan")
    if int(np.sum(fin_v)) >= 2:
        tv = trace.timestamps_s[fin_v]
        mv = trace.mem_used_mib[fin_v]
        v_lo = int(np.searchsorted(tv, c_start, side="right"))
        v_hi = int(np.searchsorted(tv, c_end, side="left"))
        v_vals = np.concatenate(
            ([float(np.interp(c_start, tv, mv))], mv[v_lo:v_hi], [float(np.interp(c_end, tv, mv))])
        )
        peak_vram = float(np.max(v_vals))

    return {
        "overlaps": True,
        "sufficient_overlap": overlap_frac >= float(min_overlap_frac),
        "overlap_frac": overlap_frac,
        "overlap_duration_s": overlap_dur,
        "window_duration_s": win_dur,
        "energy_j": energy_j,
        "mean_power_w": mean_power_w,
        "peak_power_w": peak_power_w,
        "peak_vram_mib": peak_vram,
        "n_interior_samples": int(max(0, hi_idx - lo_idx)),
    }


# ── Cross-Hardware Wave 0 Comparison & Dynamic vs Static Analysis ───────────────────────────────────────


def load_batch_profile(path: str | Path) -> dict[str, Any]:
    """Load `batch_profile.json` from a file path or directory containing `batch_profile.json`."""
    p = Path(path)
    if p.is_dir():
        p = p / "batch_profile.json"
    if not p.is_file():
        raise FileNotFoundError(f"Batch profile JSON not found: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "rows" not in data:
        raise ValueError(f"Invalid batch_profile.json schema (missing 'rows'): {p}")
    return data


def _row_valid(row: dict[str, Any]) -> bool:
    return (
        not bool(row.get("oom"))
        and not row.get("error")
        and _is_finite(row.get("median_ms"))
        and float(row["median_ms"]) > 0.0
    )


def _row_ms_per_sample(row: dict[str, Any]) -> float:
    if _is_finite(row.get("ms_per_sample")):
        return float(row["ms_per_sample"])
    return float(row["median_ms"]) / float(row["batch_size"])


def _row_h1_ms_per_rollout(row: dict[str, Any]) -> float | None:
    if not _row_valid(row):
        return None
    if _is_finite(row.get("h1_ms_per_sample")):
        return float(row["h1_ms_per_sample"])
    h1_ms = ppb._row_h1_latency_ms(row)
    if h1_ms is None:
        return None
    return h1_ms / float(row["batch_size"])


def _estimate_vram_at_batch(batch_req: int, vram_by_b: dict[int, float]) -> tuple[float | None, bool]:
    """Exact measured peak VRAM or piecewise-linear interpolation between adjacent measured batch sizes."""
    if not vram_by_b:
        return None, False
    if batch_req in vram_by_b:
        return vram_by_b[batch_req], False
    sorted_bs = sorted(vram_by_b.keys())
    if batch_req < sorted_bs[0]:
        return vram_by_b[sorted_bs[0]], True
    if batch_req > sorted_bs[-1]:
        return None, False
    lo = max(b for b in sorted_bs if b < batch_req)
    hi = min(b for b in sorted_bs if b > batch_req)
    frac = (batch_req - lo) / float(hi - lo)
    est = vram_by_b[lo] + frac * (vram_by_b[hi] - vram_by_b[lo])
    return float(est), True


def _resolve_profile_compile_dynamic(profile_data: dict[str, Any], compiled_rows: list[dict[str, Any]]) -> bool | None:
    meta = profile_data.get("metadata", {}) or {}
    val = _parse_bool_flag(meta.get("compile_dynamic"))
    if val is not None:
        return val
    for r in compiled_rows:
        rv = _parse_bool_flag(r.get("compile_dynamic"))
        if rv is not None:
            return rv
    return None


def _resolve_profile_precision(profile_data: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    meta = profile_data.get("metadata", {}) or {}
    prec = meta.get("precision_resolved") or meta.get("precision")
    if prec:
        return str(prec).lower()
    for r in rows:
        if r.get("precision"):
            return str(r["precision"]).lower()
    return "unknown"


def build_cross_hardware_table(
    profiles: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build cross-hardware Wave 0 comparison rows for every `(hardware_profile, size, mode)`."""
    table_rows: list[dict[str, Any]] = []
    optimal_by_profile: dict[str, dict[str, Any]] = {}

    for label, pdata in profiles.items():
        meta = pdata.get("metadata", {}) or {}
        rows = pdata.get("rows", []) or []
        opt = ppb.build_optimal_batches(pdata)
        optimal_by_profile[label] = opt

        gpu_name = str(meta.get("gpu_name") or label)
        gpu_total_vram_mb = (
            float(meta["gpu_total_vram_mb"]) if _is_finite(meta.get("gpu_total_vram_mb")) else float("nan")
        )
        precision = _resolve_profile_precision(pdata, rows)

        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for r in rows:
            sz = str(r["size"]).lower()
            md = str(r["mode"]).lower()
            grouped.setdefault(sz, {}).setdefault(md, []).append(r)

        for sz in sorted(grouped.keys(), key=_size_sort_key):
            mode_map = grouped[sz]
            # Index valid eager rows for exact compile speedup calculations
            eager_valid_by_b: dict[int, dict[str, Any]] = {}
            eager_best_mps: float | None = None
            if "eager" in mode_map:
                e_valid = [r for r in mode_map["eager"] if _row_valid(r)]
                eager_valid_by_b = {int(r["batch_size"]): r for r in e_valid}
                if e_valid:
                    eager_best_mps = min(_row_ms_per_sample(r) for r in e_valid)

            mode_order = [m for m in ("eager", "compiled") if m in mode_map] + [
                m for m in sorted(mode_map.keys()) if m not in ("eager", "compiled")
            ]
            for md in mode_order:
                m_rows = sorted(mode_map[md], key=lambda x: int(x["batch_size"]))
                valid = [r for r in m_rows if _row_valid(r)]
                oom_rows = [r for r in m_rows if bool(r.get("oom"))]

                valid_by_b = {int(r["batch_size"]): r for r in valid}
                vram_by_b = {
                    int(r["batch_size"]): float(r["peak_vram_mb"])
                    for r in valid
                    if _is_finite(r.get("peak_vram_mb"))
                }
                comp_dyn = (
                    _resolve_profile_compile_dynamic(pdata, m_rows) if md == "compiled" else None
                )

                b_oom = int(oom_rows[0]["batch_size"]) if oom_rows else None
                if not valid:
                    table_rows.append(
                        {
                            "profile": label,
                            "gpu_name": gpu_name,
                            "gpu_total_vram_mb": gpu_total_vram_mb,
                            "precision": precision,
                            "compile_dynamic": comp_dyn,
                            "size": sz,
                            "mode": md,
                            "B_max_fit": None,
                            "B_oom": b_oom,
                            "B_star": None,
                            "B_star_h1": None,
                            "step_ms@B1": None,
                            "step_ms@B8": None,
                            "step_ms@B16": None,
                            "step_ms@B_star": None,
                            "ms_per_sample@B_star": None,
                            "compile_speedup@B1": None,
                            "compile_speedup@B8": None,
                            "compile_speedup@B_star": None,
                            "compile_speedup_same_B_star": None,
                            "vram_mb@B1": None,
                            "vram_mb@B8": None,
                            "vram_mb@B16": None,
                            "vram_mb@B_star": None,
                            "h1_ms_per_rollout@B8": None,
                            "h1_ms_per_rollout@B_star": None,
                            "proj_cem_official_s": None,
                            "proj_cem_official_b16_s": None,
                            "proj_cem_heavy_s": None,
                            "proj_cem_128_s": None,
                            "proj_cem_3_s": None,
                            "proj_ray_gn_s": None,
                            "cem_opt_batch": None,
                            "cem_peak_vram_mb": None,
                            "ray_gn_peak_vram_mb": None,
                            "ray_gn_vram_interpolated": False,
                            "cem_to_raygn_vram_ratio": None,
                            "bstar_to_b8_vram_ratio": None,
                        }
                    )
                    continue

                b_max_fit = int(valid[-1]["batch_size"])
                best_step = min(valid, key=_row_ms_per_sample)
                b_star = int(best_step["batch_size"])
                best_mps = _row_ms_per_sample(best_step)

                valid_h1 = [r for r in valid if _row_h1_ms_per_rollout(r) is not None]
                best_h1 = min(valid_h1, key=lambda r: float(_row_h1_ms_per_rollout(r))) if valid_h1 else best_step
                b_star_h1 = int(best_h1["batch_size"])

                def _step_ms(b: int) -> float | None:
                    r = valid_by_b.get(b)
                    return round(float(r["median_ms"]), 4) if r is not None else None

                def _vram_mb(b: int) -> float | None:
                    return round(vram_by_b[b], 2) if b in vram_by_b else None

                def _comp_sp(b: int) -> float | None:
                    if md != "compiled":
                        return None
                    er = eager_valid_by_b.get(b)
                    cr = valid_by_b.get(b)
                    if er is None or cr is None:
                        return None
                    c_ms = float(cr["median_ms"])
                    return round(float(er["median_ms"]) / c_ms, 3) if c_ms > 0 else None

                # Optimal-throughput compile speedup (matches optimal_batches.json)
                comp_sp_bstar = (
                    round(eager_best_mps / best_mps, 3)
                    if (md == "compiled" and eager_best_mps is not None and best_mps > 0)
                    else None
                )
                comp_sp_same_bstar = _comp_sp(b_star)

                h1_b8 = _row_h1_ms_per_rollout(valid_by_b[8]) if 8 in valid_by_b else None
                h1_bstar = _row_h1_ms_per_rollout(best_step)

                # Reuse exact episode projections from profile_predictor_batches.build_optimal_batches
                opt_mode = ((opt.get("sizes") or {}).get(sz) or {}).get("modes", {}).get(md, {})
                projs = opt_mode.get("projected_episodes") or {}
                cem_off = projs.get("CEM-Official") or {}
                cem_heavy = projs.get("CEM-Heavy") or {}
                cem_128 = projs.get("CEM-128") or {}
                cem_3 = projs.get("CEM-3") or {}
                ray_gn = projs.get("Ray-GN") or {}

                cem_opt_b = cem_off.get("batch_used_optimal")
                if cem_opt_b is None:
                    cem_opt_b = b_star
                cem_vram_mb, _ = _estimate_vram_at_batch(int(cem_opt_b), vram_by_b)
                ray_vram_mb, ray_vram_interp = _estimate_vram_at_batch(6, vram_by_b)

                cem_to_raygn_vram = (
                    round(cem_vram_mb / ray_vram_mb, 3)
                    if (cem_vram_mb is not None and ray_vram_mb is not None and ray_vram_mb > 0)
                    else None
                )
                vram_bstar = _vram_mb(b_star)
                vram_b8 = _vram_mb(8)
                bstar_to_b8_vram = (
                    round(vram_bstar / vram_b8, 3)
                    if (vram_bstar is not None and vram_b8 is not None and vram_b8 > 0)
                    else None
                )

                table_rows.append(
                    {
                        "profile": label,
                        "gpu_name": gpu_name,
                        "gpu_total_vram_mb": round(gpu_total_vram_mb, 1) if math.isfinite(gpu_total_vram_mb) else None,
                        "precision": precision,
                        "compile_dynamic": comp_dyn,
                        "size": sz,
                        "mode": md,
                        "B_max_fit": b_max_fit,
                        "B_oom": b_oom,
                        "B_star": b_star,
                        "B_star_h1": b_star_h1,
                        "step_ms@B1": _step_ms(1),
                        "step_ms@B8": _step_ms(8),
                        "step_ms@B16": _step_ms(16),
                        "step_ms@B_star": _step_ms(b_star),
                        "ms_per_sample@B_star": round(best_mps, 5),
                        "compile_speedup@B1": _comp_sp(1),
                        "compile_speedup@B8": _comp_sp(8),
                        "compile_speedup@B_star": comp_sp_bstar,
                        "compile_speedup_same_B_star": comp_sp_same_bstar,
                        "vram_mb@B1": _vram_mb(1),
                        "vram_mb@B8": vram_b8,
                        "vram_mb@B16": _vram_mb(16),
                        "vram_mb@B_star": vram_bstar,
                        "h1_ms_per_rollout@B8": round(h1_b8, 5) if h1_b8 is not None else None,
                        "h1_ms_per_rollout@B_star": round(h1_bstar, 5) if h1_bstar is not None else None,
                        "proj_cem_official_s": cem_off.get("projected_ep_s_optimal"),
                        "proj_cem_official_b16_s": cem_off.get("projected_ep_s_baseline"),
                        "proj_cem_heavy_s": cem_heavy.get("projected_ep_s_optimal"),
                        "proj_cem_128_s": cem_128.get("projected_ep_s_optimal"),
                        "proj_cem_3_s": cem_3.get("projected_ep_s_optimal"),
                        "proj_ray_gn_s": ray_gn.get("projected_ep_s_optimal"),
                        "cem_opt_batch": int(cem_opt_b) if cem_opt_b is not None else None,
                        "cem_peak_vram_mb": round(cem_vram_mb, 2) if cem_vram_mb is not None else None,
                        "ray_gn_peak_vram_mb": round(ray_vram_mb, 2) if ray_vram_mb is not None else None,
                        "ray_gn_vram_interpolated": bool(ray_vram_interp),
                        "cem_to_raygn_vram_ratio": cem_to_raygn_vram,
                        "bstar_to_b8_vram_ratio": bstar_to_b8_vram,
                    }
                )

    return table_rows, optimal_by_profile


def _gpu_family_key(gpu_name: str) -> str:
    low = gpu_name.lower()
    for fam in ("h200", "h100", "a100", "l40s", "l40", "v100", "rtx 8000", "rtx8000", "a6000", "rtx 4090"):
        if fam in low:
            return fam.replace(" ", "")
    return low.strip()


def compare_dynamic_vs_static(
    profiles: dict[str, dict[str, Any]],
    hw_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Directly compare compiled `dynamic=True` vs `dynamic=False` profiles on the same GPU & precision."""
    # Classify profiles with compiled rows by (gpu_family, precision, compile_dynamic)
    by_gp: dict[tuple[str, str], dict[bool, list[tuple[str, str]]]] = {}
    for label, pdata in profiles.items():
        rows = pdata.get("rows", []) or []
        comp_rows = [r for r in rows if str(r.get("mode", "")).lower() == "compiled"]
        if not comp_rows:
            continue
        meta = pdata.get("metadata", {}) or {}
        gpu_name = str(meta.get("gpu_name") or "unknown").strip()
        gpu_fam = _gpu_family_key(gpu_name)
        prec = _resolve_profile_precision(pdata, rows)
        dyn_flag = _resolve_profile_compile_dynamic(pdata, comp_rows)
        if dyn_flag is None:
            low = label.lower()
            if "stat" in low:
                dyn_flag = False
            elif "dyn" in low:
                dyn_flag = True
        if dyn_flag is not None:
            by_gp.setdefault((gpu_fam, prec), {}).setdefault(dyn_flag, []).append((label, gpu_name))

    hw_lookup = {(r["profile"], r["size"], r["mode"]): r for r in hw_rows}
    comparisons: list[dict[str, Any]] = []

    for (_gpu_fam, prec), flags_map in sorted(by_gp.items()):
        dyn_entries = flags_map.get(True, [])
        stat_entries = flags_map.get(False, [])
        if not dyn_entries or not stat_entries:
            continue
        for dyn_lbl, dyn_gpu in dyn_entries:
            for stat_lbl, stat_gpu in stat_entries:
                gpu_name = dyn_gpu if dyn_gpu == stat_gpu else f"{dyn_gpu} vs {stat_gpu}"
                gpu_exact_match = dyn_gpu == stat_gpu
                dyn_rows = [
                    r for r in profiles[dyn_lbl].get("rows", []) if str(r.get("mode", "")).lower() == "compiled"
                ]
                stat_rows = [
                    r for r in profiles[stat_lbl].get("rows", []) if str(r.get("mode", "")).lower() == "compiled"
                ]
                dyn_by_sb = {(str(r["size"]).lower(), int(r["batch_size"])): r for r in dyn_rows if _row_valid(r)}
                stat_by_sb = {(str(r["size"]).lower(), int(r["batch_size"])): r for r in stat_rows if _row_valid(r)}
                common_sizes = sorted(
                    {sz for sz, _ in dyn_by_sb} & {sz for sz, _ in stat_by_sb},
                    key=_size_sort_key,
                )

                per_batch: list[dict[str, Any]] = []
                per_size: list[dict[str, Any]] = []
                for sz in common_sizes:
                    common_bs = sorted(
                        b for (s, b) in (set(dyn_by_sb.keys()) & set(stat_by_sb.keys())) if s == sz
                    )
                    if not common_bs:
                        continue
                    warmup_dyn_sum = 0.0
                    warmup_stat_sum = 0.0
                    b_recs: dict[int, dict[str, Any]] = {}
                    for b in common_bs:
                        dr = dyn_by_sb[(sz, b)]
                        sr = stat_by_sb[(sz, b)]
                        d_step = float(dr["median_ms"])
                        s_step = float(sr["median_ms"])
                        step_sp = d_step / s_step if s_step > 0 else float("nan")
                        d_h1 = ppb._row_h1_latency_ms(dr)
                        s_h1 = ppb._row_h1_latency_ms(sr)
                        h1_sp = (d_h1 / s_h1) if (d_h1 and s_h1 and s_h1 > 0) else float("nan")
                        d_vram = float(dr["peak_vram_mb"]) if _is_finite(dr.get("peak_vram_mb")) else float("nan")
                        s_vram = float(sr["peak_vram_mb"]) if _is_finite(sr.get("peak_vram_mb")) else float("nan")
                        d_warm = float(dr["compile_warmup_s"]) if _is_finite(dr.get("compile_warmup_s")) else 0.0
                        s_warm = float(sr["compile_warmup_s"]) if _is_finite(sr.get("compile_warmup_s")) else 0.0
                        warmup_dyn_sum += d_warm
                        warmup_stat_sum += s_warm

                        rec = {
                            "size": sz,
                            "batch_size": b,
                            "dyn_step_ms": round(d_step, 4),
                            "stat_step_ms": round(s_step, 4),
                            "step_speedup_stat_vs_dyn": round(step_sp, 4) if math.isfinite(step_sp) else None,
                            "step_pct_delta_stat_vs_dyn": round(100.0 * (s_step - d_step) / d_step, 2) if d_step > 0 else None,
                            "dyn_h1_ms": round(d_h1, 4) if d_h1 is not None else None,
                            "stat_h1_ms": round(s_h1, 4) if s_h1 is not None else None,
                            "h1_speedup_stat_vs_dyn": round(h1_sp, 4) if math.isfinite(h1_sp) else None,
                            "dyn_vram_mb": round(d_vram, 2) if math.isfinite(d_vram) else None,
                            "stat_vram_mb": round(s_vram, 2) if math.isfinite(s_vram) else None,
                            "vram_delta_mb_stat_minus_dyn": (
                                round(s_vram - d_vram, 2) if (math.isfinite(d_vram) and math.isfinite(s_vram)) else None
                            ),
                            "dyn_warmup_s": round(d_warm, 3),
                            "stat_warmup_s": round(s_warm, 3),
                        }
                        per_batch.append(rec)
                        b_recs[b] = rec

                    max_common_b = common_bs[-1]
                    hw_dyn = hw_lookup.get((dyn_lbl, sz, "compiled"), {})
                    hw_stat = hw_lookup.get((stat_lbl, sz, "compiled"), {})
                    d_mps = hw_dyn.get("ms_per_sample@B_star")
                    s_mps = hw_stat.get("ms_per_sample@B_star")
                    bstar_sp = round(d_mps / s_mps, 4) if (d_mps and s_mps and s_mps > 0) else None

                    cem_d = hw_dyn.get("proj_cem_official_s")
                    cem_s = hw_stat.get("proj_cem_official_s")
                    cem_sp = round(cem_d / cem_s, 4) if (cem_d and cem_s and cem_s > 0) else None

                    large_sp = b_recs[max_common_b]["step_speedup_stat_vs_dyn"]
                    ref_sp = cem_sp if cem_sp is not None else large_sp
                    if ref_sp is None:
                        verdict = "insufficient_data"
                    elif ref_sp > 1.03:
                        verdict = "static_faster"
                    elif ref_sp < 0.97:
                        verdict = "dynamic_faster"
                    else:
                        verdict = "parity_within_3pct"

                    per_size.append(
                        {
                            "size": sz,
                            "largest_common_batch": max_common_b,
                            "speedup_stat_vs_dyn@B1": b_recs.get(1, {}).get("step_speedup_stat_vs_dyn"),
                            "speedup_stat_vs_dyn@B8": b_recs.get(8, {}).get("step_speedup_stat_vs_dyn"),
                            "speedup_stat_vs_dyn@B16": b_recs.get(16, {}).get("step_speedup_stat_vs_dyn"),
                            "speedup_stat_vs_dyn@max_common_B": large_sp,
                            "speedup_stat_vs_dyn@B_star": bstar_sp,
                            "proj_cem_official_dyn_s": cem_d,
                            "proj_cem_official_stat_s": cem_s,
                            "proj_cem_official_speedup_stat_vs_dyn": cem_sp,
                            "total_warmup_dyn_s": round(warmup_dyn_sum, 2),
                            "total_warmup_stat_s": round(warmup_stat_sum, 2),
                            "warmup_overhead_ratio_stat_vs_dyn": (
                                round(warmup_stat_sum / warmup_dyn_sum, 2) if warmup_dyn_sum > 0 else None
                            ),
                            "verdict": verdict,
                        }
                    )

                comparisons.append(
                    {
                        "gpu_name": gpu_name,
                        "gpu_name_dynamic": dyn_gpu,
                        "gpu_name_static": stat_gpu,
                        "gpu_exact_match": gpu_exact_match,
                        "precision": prec,
                        "dynamic_profile": dyn_lbl,
                        "static_profile": stat_lbl,
                        "per_size": per_size,
                        "per_batch": per_batch,
                    }
                )

    return {"pairs": comparisons}


def compare_precision_and_hardware(hw_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compare same-GPU precisions (e.g., bf16 vs fp16) and cross-GPU speedups at matched (size, mode)."""
    # Group compiled rows (falling back to eager) per profile
    by_prof_size_mode = {(r["profile"], r["size"], r["mode"]): r for r in hw_rows}
    profiles_meta: dict[str, tuple[str, str, bool | None]] = {}
    for r in hw_rows:
        if r["profile"] not in profiles_meta or r["mode"] == "compiled":
            profiles_meta[r["profile"]] = (r["gpu_name"], r["precision"], r["compile_dynamic"])

    precision_pairs: list[dict[str, Any]] = []
    cross_gpu_pairs: list[dict[str, Any]] = []
    prof_names = list(profiles_meta.keys())

    for i in range(len(prof_names)):
        for j in range(i + 1, len(prof_names)):
            pa, pb = prof_names[i], prof_names[j]
            ga, preca, dyna = profiles_meta[pa]
            gb, precb, dynb = profiles_meta[pb]
            # Same GPU, different precision (and same compile_dynamic if compiled)
            if ga == gb and preca != precb and (dyna == dynb or dyna is None or dynb is None):
                sz_recs = []
                for sz in sorted({r["size"] for r in hw_rows}, key=_size_sort_key):
                    for md in ("compiled", "eager"):
                        ra = by_prof_size_mode.get((pa, sz, md))
                        rb = by_prof_size_mode.get((pb, sz, md))
                        if ra and rb and ra.get("ms_per_sample@B_star") and rb.get("ms_per_sample@B_star"):
                            ratio = ra["ms_per_sample@B_star"] / rb["ms_per_sample@B_star"]
                            sz_recs.append(
                                {
                                    "size": sz,
                                    "mode": md,
                                    "a_ms_per_sample@B_star": ra["ms_per_sample@B_star"],
                                    "b_ms_per_sample@B_star": rb["ms_per_sample@B_star"],
                                    "speedup_b_over_a": round(ratio, 3),
                                    "a_B_max_fit": ra["B_max_fit"],
                                    "b_B_max_fit": rb["B_max_fit"],
                                }
                            )
                if sz_recs:
                    precision_pairs.append(
                        {"gpu_name": ga, "profile_a": pa, "precision_a": preca, "profile_b": pb, "precision_b": precb, "rows": sz_recs}
                    )
            # Different GPU
            elif ga != gb:
                sz_recs = []
                for sz in sorted({r["size"] for r in hw_rows}, key=_size_sort_key):
                    for md in ("compiled", "eager"):
                        ra = by_prof_size_mode.get((pa, sz, md))
                        rb = by_prof_size_mode.get((pb, sz, md))
                        if ra and rb and ra.get("ms_per_sample@B_star") and rb.get("ms_per_sample@B_star"):
                            ratio = ra["ms_per_sample@B_star"] / rb["ms_per_sample@B_star"]
                            sz_recs.append(
                                {
                                    "size": sz,
                                    "mode": md,
                                    "a_ms_per_sample@B_star": ra["ms_per_sample@B_star"],
                                    "b_ms_per_sample@B_star": rb["ms_per_sample@B_star"],
                                    "speedup_b_over_a": round(ratio, 3),
                                    "a_proj_cem_official_s": ra["proj_cem_official_s"],
                                    "b_proj_cem_official_s": rb["proj_cem_official_s"],
                                    "a_B_max_fit": ra["B_max_fit"],
                                    "b_B_max_fit": rb["B_max_fit"],
                                }
                            )
                if sz_recs:
                    cross_gpu_pairs.append(
                        {"profile_a": pa, "gpu_a": ga, "profile_b": pb, "gpu_b": gb, "rows": sz_recs}
                    )

    return {"precision_pairs": precision_pairs, "cross_gpu_pairs": cross_gpu_pairs}


# ── Closed-Loop `plan_log.jsonl` Window Extraction & EffAI Pareto Integration ───────────────────────────


@dataclass
class EpisodeTimeWindow:
    seed: int | None
    source_dir: str
    call_windows: list[tuple[float, float]]  # [(t_start, t_end), ...] per planning call
    in_loop_window: tuple[float, float] | None  # (first_t_start, last_t_end)


def _parse_plan_log_jsonl(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with open(log_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if isinstance(rec, dict):
                    out.append(rec)
            except json.JSONDecodeError:
                continue
    return out


def _calls_to_episode_window(ep_calls: list[dict[str, Any]], seed: int | None, source_dir: str) -> EpisodeTimeWindow | None:
    call_wins: list[tuple[float, float]] = []
    for c in ep_calls:
        ts = c.get("t_start")
        if not _is_finite(ts):
            continue
        t0 = float(ts)
        te = c.get("t_end")
        if _is_finite(te):
            t1 = float(te)
        elif _is_finite(c.get("seconds")):
            t1 = t0 + float(c["seconds"])
        else:
            continue
        if t1 > t0:
            call_wins.append((t0, t1))
    if not call_wins:
        return None
    call_wins.sort(key=lambda w: w[0])
    in_loop = (call_wins[0][0], max(w[1] for w in call_wins))
    return EpisodeTimeWindow(seed=seed, source_dir=source_dir, call_windows=call_wins, in_loop_window=in_loop)


def extract_episode_time_windows(run_dirs: Sequence[str | Path]) -> list[EpisodeTimeWindow]:
    """Extract per-episode `[t_start, t_end]` call and in-loop windows from `plan_log.jsonl`."""
    episodes: list[EpisodeTimeWindow] = []
    seen_seeds: set[tuple[str, int | None, int]] = set()

    for raw_d in run_dirs:
        d = Path(raw_d)
        if not d.is_dir():
            continue

        # 1. Per-setup subdirs `s<scene>_<seed>/plan_log.jsonl`
        sub_found_seeds: set[int] = set()
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            ms = SUBDIR_SETUP_RE.match(sub.name)
            if not ms:
                continue
            seed = int(ms.group("seed"))
            sub_log = _parse_plan_log_jsonl(sub / "plan_log.jsonl")
            if not sub_log:
                continue
            calls = [c for c in sub_log if c.get("seed") in (None, seed)]
            starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
            ep_calls = calls[starts[-1] :] if starts else calls
            ew = _calls_to_episode_window(ep_calls, seed=seed, source_dir=str(sub.resolve()))
            if ew is not None:
                episodes.append(ew)
                sub_found_seeds.add(seed)

        # 2. Root `plan_log.jsonl`
        root_log = _parse_plan_log_jsonl(d / "plan_log.jsonl")
        if not root_log:
            continue

        has_seed = any(c.get("seed") is not None for c in root_log)
        if has_seed:
            by_seed: dict[int, list[dict[str, Any]]] = {}
            for c in root_log:
                if c.get("seed") is not None:
                    by_seed.setdefault(int(c["seed"]), []).append(c)
            for seed, calls in sorted(by_seed.items()):
                if seed in sub_found_seeds:
                    continue
                starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
                ep_calls = calls[starts[-1] :] if starts else calls
                ew = _calls_to_episode_window(ep_calls, seed=seed, source_dir=str(d.resolve()))
                if ew is not None:
                    episodes.append(ew)
        else:
            # Segment by `global_step == 0` when seed field is absent
            starts = [i for i, c in enumerate(root_log) if c.get("global_step") == 0]
            if not starts:
                starts = [0]
            for idx, st in enumerate(starts):
                end = starts[idx + 1] if idx + 1 < len(starts) else len(root_log)
                ew = _calls_to_episode_window(root_log[st:end], seed=None, source_dir=str(d.resolve()))
                key = (str(d.resolve()), None, idx)
                if ew is not None and key not in seen_seeds:
                    seen_seeds.add(key)
                    episodes.append(ew)

    return episodes


def integrate_episode_windows_against_traces(
    episodes: Sequence[EpisodeTimeWindow],
    labeled_traces: Sequence[tuple[str, GpuTelemetryTrace]],
    *,
    min_overlap_frac: float = 0.80,
) -> dict[str, Any]:
    """Integrate episode planning-call & in-loop windows against overlapping GPU telemetry traces."""
    if not episodes or not labeled_traces:
        return {
            "matched": False,
            "n_episodes_total": len(episodes),
            "n_episodes_matched": 0,
            "plan_energy_j_mean": float("nan"),
            "in_loop_energy_j_mean": float("nan"),
            "mean_power_w": float("nan"),
            "peak_vram_mib": float("nan"),
            "overlap_frac_mean": 0.0,
            "energy_method": "none",
            "telemetry_sources": [],
        }

    ep_plan_energies: list[float] = []
    ep_in_loop_energies: list[float] = []
    ep_mean_powers: list[float] = []
    ep_peak_vrams: list[float] = []
    ep_overlaps: list[float] = []
    matched_labels: set[str] = set()
    used_multi_gpu_avg = False

    for ep in episodes:
        if not ep.call_windows:
            continue
        ep_t0 = ep.call_windows[0][0]
        ep_t1 = max(w[1] for w in ep.call_windows)

        # Find all traces whose span overlaps [ep_t0, ep_t1]
        cand_traces: list[tuple[str, GpuTelemetryTrace]] = []
        for lbl, tr in labeled_traces:
            if tr.timestamps_s.size < 2:
                continue
            if float(tr.timestamps_s[0]) <= ep_t1 and float(tr.timestamps_s[-1]) >= ep_t0:
                cand_traces.append((lbl, tr))
        if not cand_traces:
            continue

        # Evaluate each candidate trace on the episode's call windows
        trace_evals: list[tuple[str, GpuTelemetryTrace, float, float, float, float, float]] = []
        for lbl, tr in cand_traces:
            total_win_dur = 0.0
            total_ov_dur = 0.0
            total_call_e = 0.0
            peak_v = float("nan")
            all_calls_ok = True
            for w0, w1 in ep.call_windows:
                res = integrate_power_window(tr, w0, w1, min_overlap_frac=min_overlap_frac)
                total_win_dur += res["window_duration_s"]
                total_ov_dur += res["overlap_duration_s"]
                if not res["sufficient_overlap"] or not _is_finite(res["energy_j"]):
                    all_calls_ok = False
                    break
                # Scale slightly only if partial overlap in [min_overlap_frac, 1.0) so Joules reflects full call
                scale = (res["window_duration_s"] / res["overlap_duration_s"]) if res["overlap_duration_s"] > 0 else 1.0
                total_call_e += float(res["energy_j"]) * scale
                if _is_finite(res["peak_vram_mib"]):
                    peak_v = res["peak_vram_mib"] if not math.isfinite(peak_v) else max(peak_v, res["peak_vram_mib"])
            if not all_calls_ok or total_win_dur <= 0.0:
                continue

            ov_frac = total_ov_dur / total_win_dur
            in_loop_e = float("nan")
            if ep.in_loop_window is not None:
                il_res = integrate_power_window(
                    tr, ep.in_loop_window[0], ep.in_loop_window[1], min_overlap_frac=min_overlap_frac
                )
                if il_res["sufficient_overlap"] and _is_finite(il_res["energy_j"]):
                    il_scale = (
                        il_res["window_duration_s"] / il_res["overlap_duration_s"]
                        if il_res["overlap_duration_s"] > 0
                        else 1.0
                    )
                    in_loop_e = float(il_res["energy_j"]) * il_scale
            mean_pw = total_call_e / total_win_dur
            trace_evals.append((lbl, tr, total_call_e, in_loop_e, mean_pw, peak_v, ov_frac))

        if not trace_evals:
            continue

        # Prefer highest-overlap traces; if multiple GPUs in the same multi-GPU file overlap equally,
        # average their single-GPU energy/power honestly and mark as multi-GPU mean.
        best_ov = max(x[6] for x in trace_evals)
        top_evals = [x for x in trace_evals if x[6] >= best_ov - 1e-3]
        if len(top_evals) > 1:
            used_multi_gpu_avg = True

        ep_plan_energies.append(float(np.mean([x[2] for x in top_evals])))
        il_vals = [x[3] for x in top_evals if _is_finite(x[3])]
        if il_vals:
            ep_in_loop_energies.append(float(np.mean(il_vals)))
        ep_mean_powers.append(float(np.mean([x[4] for x in top_evals])))
        pv_vals = [x[5] for x in top_evals if _is_finite(x[5])]
        if pv_vals:
            ep_peak_vrams.append(float(np.max(pv_vals)))
        ep_overlaps.append(float(np.mean([x[6] for x in top_evals])))
        for x in top_evals:
            matched_labels.add(x[0])

    if not ep_plan_energies:
        return {
            "matched": False,
            "n_episodes_total": len(episodes),
            "n_episodes_matched": 0,
            "plan_energy_j_mean": float("nan"),
            "in_loop_energy_j_mean": float("nan"),
            "mean_power_w": float("nan"),
            "peak_vram_mib": float("nan"),
            "overlap_frac_mean": 0.0,
            "energy_method": "none",
            "telemetry_sources": [],
        }

    method = "exact_window_trapezoid_multi_gpu_mean" if used_multi_gpu_avg else "exact_window_trapezoid"
    return {
        "matched": True,
        "n_episodes_total": len(episodes),
        "n_episodes_matched": len(ep_plan_energies),
        "plan_energy_j_mean": float(np.mean(ep_plan_energies)),
        "in_loop_energy_j_mean": float(np.mean(ep_in_loop_energies)) if ep_in_loop_energies else float("nan"),
        "mean_power_w": float(np.mean(ep_mean_powers)),
        "peak_vram_mib": float(np.max(ep_peak_vrams)) if ep_peak_vrams else float("nan"),
        "overlap_frac_mean": float(np.mean(ep_overlaps)),
        "energy_method": method,
        "telemetry_sources": sorted(matched_labels),
    }


def load_suite_summary_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Load `summary_metrics.csv` written by `scripts/analyze_final_results.py`."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"Suite summary CSV not found: {p}")

    numeric_cols = {
        "n_episodes",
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
        "in_loop_s_mean",
        "seq_calls_mean",
        "gpu_mem_peak_gb_mean",
        "hit_boundary_frac_mean",
        "alpha_count",
        "alpha_median",
        "alpha_frac_ge_4",
    }
    rows: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            rec: dict[str, Any] = {}
            for k, v in raw.items():
                if k in numeric_cols:
                    s = (v or "").strip()
                    if not s:
                        rec[k] = float("nan")
                    elif k in ("n_episodes", "alpha_count"):
                        rec[k] = int(float(s))
                    else:
                        rec[k] = float(s)
                else:
                    rec[k] = (v or "").strip()
            rows.append(rec)
    return rows


def discover_run_dirs_for_summary(
    summary_csv_path: str | Path,
    suite_root: str | Path | None = None,
) -> dict[tuple[str, str, str], list[Path]]:
    """Locate raw run directories (holding `plan_log.jsonl`) per `(task, size, tag)`."""
    mapping: dict[tuple[str, str, str], list[Path]] = {}
    summary_p = Path(summary_csv_path)

    # 1. Exact provenance from sibling `claim_receipts.json` (generated by `analyze_final_results.py`)
    receipts_p = summary_p.parent / "claim_receipts.json"
    if receipts_p.is_file():
        try:
            receipts = json.loads(receipts_p.read_text(encoding="utf-8"))
            for item in receipts.get("summary_receipts", []):
                key = (str(item.get("task", "")), str(item.get("size", "")), str(item.get("tag", "")))
                dirs = [Path(d) for d in item.get("source_dirs", []) if Path(d).is_dir()]
                if dirs:
                    mapping[key] = dirs
        except Exception:
            pass

    # 2. Optional explicit `--suite-root` walk (matches `analyze_final_results.py` shard pooling)
    if suite_root is not None:
        root_p = Path(suite_root)
        if root_p.is_dir():
            known_tasks = ("reach", "reach_paper", "objreach", "objreach_paper", "obstacle", "obstacle_paper", "push", "push_paper")
            task_dirs: list[tuple[str | None, Path]] = []
            children = [p for p in sorted(root_p.iterdir()) if p.is_dir()]
            matched_tasks = [p for p in children if p.name in known_tasks]
            if matched_tasks:
                for td in matched_tasks:
                    task_dirs.append((td.name.replace("_paper", ""), td))
            else:
                task_dirs.append((None, root_p))

            for task_hint, tdir in task_dirs:
                grouped: dict[str, list[Path]] = {}
                for sub in sorted(p for p in tdir.iterdir() if p.is_dir()):
                    if sub.name in ("analysis", "worker_logs", "figures"):
                        continue
                    m = SHARD_SUFFIX_RE.match(sub.name)
                    base_tag = m.group("base") if m else sub.name
                    grouped.setdefault(base_tag, []).append(sub)
                for tag_name, dirs in grouped.items():
                    # Match by tag + optional task across any size key if not already populated
                    mapping.setdefault((task_hint or "*", "*", tag_name), dirs)

    return mapping


def _compute_pareto_flags(
    rows: Sequence[dict[str, Any]],
    x_key: str,
    y_key: str = "final_reward_mean",
) -> list[bool]:
    """Return True for non-dominated points minimizing `x_key` and maximizing `y_key`."""
    n = len(rows)
    flags = [False] * n
    valid_idx = [
        i for i, r in enumerate(rows) if _is_finite(r.get(x_key)) and float(r[x_key]) > 0.0 and _is_finite(r.get(y_key))
    ]
    for i in valid_idx:
        xi, yi = float(rows[i][x_key]), float(rows[i][y_key])
        dominated = False
        for j in valid_idx:
            if i == j:
                continue
            xj, yj = float(rows[j][x_key]), float(rows[j][y_key])
            if (xj <= xi and yj >= yi) and (xj < xi or yj > yi):
                dominated = True
                break
        flags[i] = not dominated
    return flags


def _select_fallback_telemetry(
    row: dict[str, Any],
    telemetry_summaries: dict[str, dict[str, Any]],
) -> tuple[str | None, float]:
    """Pick the best matching telemetry label & active_mean_power_w for a suite summary row."""
    if not telemetry_summaries:
        return None, float("nan")

    task = str(row.get("task", "")).lower()
    size = str(row.get("size", "")).lower()
    tag = str(row.get("tag", "")).lower()
    prec = str(row.get("precision", "")).lower()

    best_score = -1
    best_label: str | None = None
    best_power = float("nan")

    for lbl, summ in telemetry_summaries.items():
        pw = summ.get("active_mean_power_w")
        if not _is_finite(pw) or float(pw) <= 0.0:
            continue
        low = lbl.lower()
        score = 0
        if "wave2" in low or "suite" in low or "closed" in low:
            score += 3
        if task and task in low:
            score += 4
        if size and size in low:
            score += 2
        if tag and tag in low:
            score += 5
        if prec and prec in low:
            score += 1
        if score > best_score:
            best_score = score
            best_label = lbl
            best_power = float(pw)

    return best_label, best_power


def build_effai_pareto(
    summary_rows: Sequence[dict[str, Any]],
    telemetry_summaries: dict[str, dict[str, Any]],
    labeled_traces: Sequence[tuple[str, GpuTelemetryTrace]] = (),
    *,
    run_dirs_by_key: dict[tuple[str, str, str], list[Path]] | None = None,
    min_overlap_frac: float = 0.80,
) -> list[dict[str, Any]]:
    """Link closed-loop reward metrics with EffAI energy, power, and VRAM telemetry + Pareto flags."""
    run_dirs_by_key = run_dirs_by_key or {}
    out_rows: list[dict[str, Any]] = []

    for r in summary_rows:
        task = str(r.get("task") or "unknown")
        size = str(r.get("size") or "unknown").lower()
        tag = str(r.get("tag") or "unknown")
        fam = _classify_planner_family(tag)

        fin_rew = float(r.get("final_reward_mean", float("nan")))
        fin_std = float(r.get("final_reward_std", float("nan")))
        ncr = float(r.get("ncr_mean", float("nan")))
        d_t = float(r.get("d_T_cm_mean", float("nan")))
        rollouts = float(r.get("rollouts_mean", float("nan")))
        eq_fwd = float(r.get("eq_fwd_mean", float("nan")))
        plan_s = float(r.get("plan_s_mean", float("nan")))
        in_loop_s = float(r.get("in_loop_s_mean", float("nan")))
        vram_gb = float(r.get("gpu_mem_peak_gb_mean", float("nan")))
        vram_source = "plan_log_cuda_max_alloc" if math.isfinite(vram_gb) else "none"

        # 1. Attempt exact timestamp-window integration if plan_log.jsonl windows overlap telemetry
        dirs = (
            run_dirs_by_key.get((task, size, tag))
            or run_dirs_by_key.get((task, "*", tag))
            or run_dirs_by_key.get(("*", "*", tag))
            or []
        )
        win_res: dict[str, Any] = {"matched": False}
        if dirs and labeled_traces:
            ep_windows = extract_episode_time_windows(dirs)
            if ep_windows:
                win_res = integrate_episode_windows_against_traces(
                    ep_windows, labeled_traces, min_overlap_frac=min_overlap_frac
                )

        energy_j = float("nan")
        in_loop_energy_j = float("nan")
        power_w_used = float("nan")
        energy_method = "none"
        telem_source = ""
        n_matched = 0
        ov_mean = float("nan")

        if win_res.get("matched"):
            energy_j = float(win_res["plan_energy_j_mean"])
            in_loop_energy_j = float(win_res["in_loop_energy_j_mean"])
            power_w_used = float(win_res["mean_power_w"])
            energy_method = str(win_res["energy_method"])
            telem_source = ",".join(win_res.get("telemetry_sources", []))
            n_matched = int(win_res["n_episodes_matched"])
            ov_mean = float(win_res["overlap_frac_mean"])
            if not math.isfinite(vram_gb) and _is_finite(win_res.get("peak_vram_mib")):
                vram_gb = float(win_res["peak_vram_mib"]) / 1024.0
                vram_source = "nvidia_smi_window_peak"
        else:
            # 2. Fallback: active-phase measured Wattage x exact logged plan_s (explicitly labeled)
            fb_label, fb_power = _select_fallback_telemetry(r, telemetry_summaries)
            if fb_label is not None and math.isfinite(fb_power):
                power_w_used = fb_power
                telem_source = fb_label
                if math.isfinite(plan_s) and plan_s > 0.0:
                    energy_j = fb_power * plan_s
                    energy_method = "active_power_x_plan_s"
                if math.isfinite(in_loop_s) and in_loop_s > 0.0:
                    in_loop_energy_j = fb_power * in_loop_s
                if not math.isfinite(vram_gb):
                    pv = telemetry_summaries[fb_label].get("peak_vram_mib")
                    if _is_finite(pv):
                        vram_gb = float(pv) / 1024.0
                        vram_source = "nvidia_smi_run_peak"

        energy_kj = energy_j / 1000.0 if math.isfinite(energy_j) else float("nan")
        mj_per_rollout = (
            1000.0 * energy_j / rollouts
            if (math.isfinite(energy_j) and math.isfinite(rollouts) and rollouts > 0.0)
            else float("nan")
        )
        mj_per_eq_fwd = (
            1000.0 * energy_j / eq_fwd
            if (math.isfinite(energy_j) and math.isfinite(eq_fwd) and eq_fwd > 0.0)
            else float("nan")
        )
        rew_per_j = (
            fin_rew / energy_j if (math.isfinite(fin_rew) and math.isfinite(energy_j) and energy_j > 0.0) else float("nan")
        )
        rew_per_s = (
            fin_rew / plan_s if (math.isfinite(fin_rew) and math.isfinite(plan_s) and plan_s > 0.0) else float("nan")
        )
        ncr_per_j = (
            ncr / energy_j if (math.isfinite(ncr) and math.isfinite(energy_j) and energy_j > 0.0) else float("nan")
        )
        ncr_per_s = (
            ncr / plan_s if (math.isfinite(ncr) and math.isfinite(plan_s) and plan_s > 0.0) else float("nan")
        )

        out_rows.append(
            {
                "task": task,
                "size": size,
                "planner": tag,
                "planner_family": fam,
                "n_episodes": int(r["n_episodes"]) if _is_finite(r.get("n_episodes")) else None,
                "compiled": r.get("compiled", ""),
                "precision": r.get("precision", ""),
                "final_reward_mean": round(fin_rew, 4) if math.isfinite(fin_rew) else None,
                "final_reward_std": round(fin_std, 4) if math.isfinite(fin_std) else None,
                "ncr_mean": round(ncr, 4) if math.isfinite(ncr) else None,
                "d_T_cm_mean": round(d_t, 2) if math.isfinite(d_t) else None,
                "rollouts_mean": round(rollouts, 1) if math.isfinite(rollouts) else None,
                "eq_fwd_mean": round(eq_fwd, 1) if math.isfinite(eq_fwd) else None,
                "plan_s_mean": round(plan_s, 3) if math.isfinite(plan_s) else None,
                "in_loop_s_mean": round(in_loop_s, 3) if math.isfinite(in_loop_s) else None,
                "peak_vram_gb": round(vram_gb, 3) if math.isfinite(vram_gb) else None,
                "vram_source": vram_source,
                "power_w_used": round(power_w_used, 2) if math.isfinite(power_w_used) else None,
                "energy_j_per_ep": round(energy_j, 2) if math.isfinite(energy_j) else None,
                "energy_kj_per_ep": round(energy_kj, 4) if math.isfinite(energy_kj) else None,
                "in_loop_energy_j_per_ep": round(in_loop_energy_j, 2) if math.isfinite(in_loop_energy_j) else None,
                "mj_per_rollout": round(mj_per_rollout, 3) if math.isfinite(mj_per_rollout) else None,
                "mj_per_eq_fwd": round(mj_per_eq_fwd, 3) if math.isfinite(mj_per_eq_fwd) else None,
                "reward_per_joule": round(rew_per_j, 6) if math.isfinite(rew_per_j) else None,
                "reward_per_second": round(rew_per_s, 5) if math.isfinite(rew_per_s) else None,
                "ncr_per_joule": round(ncr_per_j, 6) if math.isfinite(ncr_per_j) else None,
                "ncr_per_second": round(ncr_per_s, 5) if math.isfinite(ncr_per_s) else None,
                "energy_method": energy_method,
                "telemetry_source": telem_source,
                "n_episodes_window_matched": n_matched,
                "window_overlap_frac_mean": round(ov_mean, 4) if math.isfinite(ov_mean) else None,
                "is_pareto_time": False,
                "is_pareto_energy": False,
                "is_pareto_vram": False,
                "is_pareto_time_task": False,
                "is_pareto_energy_task": False,
                "is_pareto_vram_task": False,
            }
        )

    # Compute Pareto frontiers strictly within each (task, size) group
    groups: dict[tuple[str, str], list[int]] = {}
    task_groups: dict[str, list[int]] = {}
    for idx, row in enumerate(out_rows):
        groups.setdefault((row["task"], row["size"]), []).append(idx)
        task_groups.setdefault(row["task"], []).append(idx)

    for idxs in groups.values():
        sub = [out_rows[i] for i in idxs]
        pt = _compute_pareto_flags(sub, "plan_s_mean", "final_reward_mean")
        pe = _compute_pareto_flags(sub, "energy_j_per_ep", "final_reward_mean")
        pv = _compute_pareto_flags(sub, "peak_vram_gb", "final_reward_mean")
        for loc_i, orig_i in enumerate(idxs):
            out_rows[orig_i]["is_pareto_time"] = pt[loc_i]
            out_rows[orig_i]["is_pareto_energy"] = pe[loc_i]
            out_rows[orig_i]["is_pareto_vram"] = pv[loc_i]

    # Compute cross-scale task-wide Pareto frontiers (guaranteed monotonic on multi-scale task plots)
    for idxs in task_groups.values():
        sub = [out_rows[i] for i in idxs]
        pt_t = _compute_pareto_flags(sub, "plan_s_mean", "final_reward_mean")
        pe_t = _compute_pareto_flags(sub, "energy_j_per_ep", "final_reward_mean")
        pv_t = _compute_pareto_flags(sub, "peak_vram_gb", "final_reward_mean")
        for loc_i, orig_i in enumerate(idxs):
            out_rows[orig_i]["is_pareto_time_task"] = pt_t[loc_i]
            out_rows[orig_i]["is_pareto_energy_task"] = pe_t[loc_i]
            out_rows[orig_i]["is_pareto_vram_task"] = pv_t[loc_i]

    out_rows.sort(key=lambda x: (x["task"], _size_sort_key(x["size"]), x["planner"]))
    return out_rows


# ── Publication-Grade Scientific Figures (300 DPI, PDF + PNG) ───────────────────────────────────────────


def _apply_pub_rcparams() -> None:
    if plt is None:
        return
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.linewidth": 1.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _style_pub_ax(ax: Any) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(colors=INK_DARK, labelsize=8.8)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.95)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, color=GRID_COLOR, alpha=0.55)
    ax.set_axisbelow(True)


def _pretty_profile_title(label: str, pdata: dict[str, Any]) -> str:
    meta = pdata.get("metadata", {}) or {}
    gpu = str(meta.get("gpu_name") or label)
    gpu_short = (
        gpu.replace("NVIDIA ", "")
        .replace("Quadro ", "")
        .replace("-SXM4-80GB", " 80GB")
        .replace("-PCIE-80GB", " 80GB")
        .replace("-SXM4-40GB", " 40GB")
    )
    prec = _resolve_profile_precision(pdata, pdata.get("rows", []) or [])
    comp_rows = [r for r in pdata.get("rows", []) if str(r.get("mode", "")).lower() == "compiled"]
    dyn = _resolve_profile_compile_dynamic(pdata, comp_rows) if comp_rows else None
    dyn_str = ""
    if dyn is True:
        dyn_str = " · dyn"
    elif dyn is False:
        dyn_str = " · stat"
    return f"{gpu_short}\n({prec}{dyn_str}) [{label}]"


def plot_hardware_saturation(
    profiles: dict[str, dict[str, Any]],
    out_png: str | Path,
    out_pdf: str | Path | None = None,
) -> None:
    """Render 300 DPI multi-hardware saturation figure: ms/candidate vs B & Peak VRAM + OOM Wall."""
    if plt is None:
        raise RuntimeError("matplotlib is required to render figures")
    if not profiles:
        return

    _apply_pub_rcparams()
    labels = list(profiles.keys())
    n_prof = len(labels)

    all_sizes_set: set[str] = set()
    all_batches_set: set[int] = set()
    for pdata in profiles.values():
        for r in pdata.get("rows", []):
            all_sizes_set.add(str(r["size"]).lower())
            all_batches_set.add(int(r["batch_size"]))
    ordered_sizes = sorted(all_sizes_set, key=_size_sort_key)
    all_batches = sorted(all_batches_set) if all_batches_set else [1, 8, 16, 32, 64, 128, 256, 512, 1024]

    if n_prof == 1:
        fig, (ax_mps_single, ax_vram_single) = plt.subplots(1, 2, figsize=(12.2, 4.9), facecolor="#FFFFFF")
        axes_mps = [ax_mps_single]
        axes_vram = [ax_vram_single]
    else:
        fig_w = max(10.0, 3.85 * n_prof + 1.0)
        fig, axes = plt.subplots(
            2,
            n_prof,
            figsize=(fig_w, 7.6),
            facecolor="#FFFFFF",
            sharey="row",
            squeeze=False,
        )
        axes_mps = list(axes[0])
        axes_vram = list(axes[1])

    has_eager = False
    has_compiled = False
    has_oom = False
    global_vram_max = 0.0
    panel_gpu_caps: list[float] = []

    for col_i, lbl in enumerate(labels):
        pdata = profiles[lbl]
        meta = pdata.get("metadata", {}) or {}
        rows = pdata.get("rows", []) or []
        ax_m = axes_mps[col_i]
        ax_v = axes_vram[col_i]
        _style_pub_ax(ax_m)
        _style_pub_ax(ax_v)

        gpu_cap_gb = (
            float(meta["gpu_total_vram_mb"]) / 1000.0
            if _is_finite(meta.get("gpu_total_vram_mb"))
            else float("nan")
        )
        panel_gpu_caps.append(gpu_cap_gb)
        if math.isfinite(gpu_cap_gb):
            global_vram_max = max(global_vram_max, gpu_cap_gb)

        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for r in rows:
            grouped.setdefault(str(r["size"]).lower(), {}).setdefault(str(r["mode"]).lower(), []).append(r)

        for sz in ordered_sizes:
            if sz not in grouped:
                continue
            col = SIZE_COLORS.get(sz, "#334155")
            for md in ("eager", "compiled"):
                m_rows = grouped[sz].get(md)
                if not m_rows:
                    continue
                m_rows = sorted(m_rows, key=lambda x: int(x["batch_size"]))
                valid = [r for r in m_rows if _row_valid(r)]
                oom_rows = [r for r in m_rows if bool(r.get("oom"))]
                if not valid:
                    continue

                is_comp = md == "compiled"
                has_compiled = has_compiled or is_comp
                has_eager = has_eager or (not is_comp)
                # When both eager & compiled are present, emphasize compiled as solid and eager as translucent dashed
                has_both_modes = ("compiled" in grouped[sz]) and ("eager" in grouped[sz])
                ls = "-" if (is_comp or not has_both_modes) else "--"
                lw = 2.0 if (is_comp or not has_both_modes) else 1.4
                alpha = 0.95 if (is_comp or not has_both_modes) else 0.55
                marker = "o" if is_comp else "^"
                ms = 4.6 if (is_comp or not has_both_modes) else 3.8

                xs = np.array([int(r["batch_size"]) for r in valid], dtype=np.float64)
                ys_mps = np.array([_row_ms_per_sample(r) for r in valid], dtype=np.float64)
                ax_m.plot(xs, ys_mps, color=col, ls=ls, lw=lw, marker=marker, ms=ms, alpha=alpha, zorder=3)

                # Optimal B* star for primary mode (compiled, or eager if compiled absent)
                if is_comp or not has_both_modes:
                    bi = int(np.argmin(ys_mps))
                    ax_m.scatter(
                        [xs[bi]],
                        [ys_mps[bi]],
                        color=col,
                        marker="*",
                        s=130,
                        edgecolor="#FFFFFF",
                        linewidth=0.7,
                        zorder=6,
                    )

                # Peak VRAM curve (in GB = MB / 1000 matching torch max_memory_allocated / 1e6 -> /1e3)
                v_valid = [r for r in valid if _is_finite(r.get("peak_vram_mb"))]
                if v_valid and (is_comp or not has_both_modes):
                    vx = np.array([int(r["batch_size"]) for r in v_valid], dtype=np.float64)
                    vy = np.array([float(r["peak_vram_mb"]) / 1000.0 for r in v_valid], dtype=np.float64)
                    global_vram_max = max(global_vram_max, float(np.max(vy)))
                    ax_v.plot(vx, vy, color=col, ls="-", lw=2.0, marker="o", ms=4.5, alpha=0.95, zorder=3)

                    if oom_rows:
                        has_oom = True
                        b_oom = float(oom_rows[0]["batch_size"])
                        oom_y = gpu_cap_gb if math.isfinite(gpu_cap_gb) else float(vy[-1]) * 1.15
                        ax_v.plot(
                            [vx[-1], b_oom],
                            [vy[-1], oom_y],
                            color=OOM_COLOR,
                            ls=":",
                            lw=1.3,
                            alpha=0.8,
                            zorder=2,
                        )
                        ax_v.scatter(
                            [b_oom],
                            [oom_y],
                            color=OOM_COLOR,
                            marker="X",
                            s=70,
                            edgecolor="#FFFFFF",
                            linewidth=0.7,
                            zorder=6,
                        )
                elif oom_rows and (is_comp or not has_both_modes):
                    has_oom = True

                # Mark first OOM batch on top panel too
                if oom_rows and (is_comp or not has_both_modes):
                    b_oom = float(oom_rows[0]["batch_size"])
                    ax_m.scatter(
                        [b_oom],
                        [ys_mps[-1]],
                        color=OOM_COLOR,
                        marker="X",
                        s=60,
                        edgecolor="#FFFFFF",
                        linewidth=0.6,
                        zorder=5,
                    )

        # Official CEM SAMPLES=16 reference line on both panels
        if all_batches and min(all_batches) <= 16 <= max(all_batches):
            ax_m.axvline(16.0, color="#64748B", ls=":", lw=1.1, alpha=0.85, zorder=1)
            ax_v.axvline(16.0, color="#64748B", ls=":", lw=1.1, alpha=0.85, zorder=1)
            if col_i == 0:
                ax_m.text(
                    16.0 * 1.12,
                    0.96,
                    "CEM\nB=16",
                    transform=ax_m.get_xaxis_transform(),
                    fontsize=7.6,
                    color=INK_MUTED,
                    va="top",
                    ha="left",
                )

        # VRAM Ceiling line & light OOM zone
        if math.isfinite(gpu_cap_gb):
            ax_v.axhline(gpu_cap_gb, color=OOM_COLOR, ls="--", lw=1.3, alpha=0.9, zorder=2)
            ax_v.text(
                all_batches[0] * 1.05,
                gpu_cap_gb * 1.015,
                f"VRAM Wall ({gpu_cap_gb:.1f} GB)",
                fontsize=7.6,
                color=OOM_COLOR,
                fontweight="bold",
                va="bottom",
                ha="left",
            )

        for ax in (ax_m, ax_v):
            ax.set_xscale("log", base=2)
            tick_bs = [b for b in all_batches if b in (1, 8, 16, 64, 256, 1024)] or all_batches
            ax.set_xticks(tick_bs)
            ax.set_xticklabels([str(b) for b in tick_bs])

        ax_m.set_yscale("log")
        title_str = _pretty_profile_title(lbl, pdata)
        if n_prof == 1:
            ax_m.set_title("A. Per-Candidate Cost & Optimal B*", color=INK_DARK, pad=8)
            ax_v.set_title("B. Peak VRAM & OOM Wall", color=INK_DARK, pad=8)
            ax_m.set_xlabel("Batch size B (candidates / call)", color=INK_DARK)
            ax_v.set_xlabel("Batch size B (candidates / call)", color=INK_DARK)
            ax_m.set_ylabel("Amortized latency (ms / candidate)", color=INK_DARK)
            ax_v.set_ylabel("Peak VRAM (GB)", color=INK_DARK)
        else:
            ax_m.set_title(title_str, color=INK_DARK, pad=7, fontsize=9.8)
            ax_v.set_xlabel("Batch size B", color=INK_DARK)
            if col_i == 0:
                ax_m.set_ylabel("Amortized cost (ms / candidate)", color=INK_DARK)
                ax_v.set_ylabel("Peak VRAM (GB)", color=INK_DARK)

    if global_vram_max > 0:
        y_top = global_vram_max * 1.14
        for ax_v, cap_gb in zip(axes_vram, panel_gpu_caps):
            ax_v.set_ylim(0.0, y_top)
            if math.isfinite(cap_gb) and cap_gb < y_top:
                ax_v.axhspan(cap_gb, y_top, color=OOM_COLOR, alpha=0.07, zorder=0)

    # Clean unified bottom legend
    handles: list[Any] = [
        mlines.Line2D([], [], color=SIZE_COLORS.get(sz, "#334155"), lw=2.4, label=f"wm-{sz.upper()}")
        for sz in ordered_sizes
    ]
    if has_compiled:
        handles.append(mlines.Line2D([], [], color=INK_DARK, lw=2.0, ls="-", marker="o", ms=4.8, label="torch.compile"))
    if has_eager:
        handles.append(mlines.Line2D([], [], color=INK_DARK, lw=1.4, ls="--", marker="^", ms=4.5, alpha=0.65, label="Eager"))
    handles.append(
        mlines.Line2D([], [], color=INK_DARK, lw=0, marker="*", ms=9.5, mfc=INK_DARK, mec="#FFFFFF", label="Optimal B*")
    )
    if has_oom:
        handles.append(
            mlines.Line2D([], [], color=OOM_COLOR, lw=0, marker="X", ms=7.2, mfc=OOM_COLOR, mec="#FFFFFF", label="First OOM")
        )

    fig.suptitle(
        "EffAI Cross-Hardware Predictor Saturation & VRAM Wall (RoboJEPA 22M–2B)",
        fontsize=12.4,
        fontweight="bold",
        color=INK_DARK,
        y=0.968,
    )
    ncol = min(len(handles), max(5, len(ordered_sizes)))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=ncol,
        fontsize=8.6,
        frameon=False,
    )
    fig.tight_layout(rect=[0.01, 0.075, 0.99, 0.935])

    out_png_p = Path(out_png)
    out_png_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png_p, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    if out_pdf is not None:
        out_pdf_p = Path(out_pdf)
        out_pdf_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf_p, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)


def _configure_clean_log_xaxis(ax: Any, xs: Sequence[float]) -> None:
    """Configure a clean human-readable log10 x-axis with zero minor-tick label collisions."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    lo, hi = min(xs), max(xs)
    x_min = lo * 0.78
    x_max = hi * 1.32
    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)

    # Generate clean 1-2-5 ticks inside [x_min, x_max]
    exp_lo = int(math.floor(math.log10(max(x_min, 1e-6)))) - 1
    exp_hi = int(math.ceil(math.log10(max(x_max, 1e-6)))) + 1
    ticks: list[float] = []
    for e in range(exp_lo, exp_hi + 1):
        for mult in (1.0, 2.0, 5.0):
            val = mult * (10.0**e)
            if x_min <= val <= x_max:
                ticks.append(val)
    if len(ticks) >= 2:
        ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_effai_pareto(
    pareto_rows: Sequence[dict[str, Any]],
    out_png: str | Path,
    out_pdf: str | Path | None = None,
) -> None:
    """Render 300 DPI 2-panel Pareto frontier: Final Reward vs Planning Time (s) & Energy (kJ) / Peak VRAM."""
    if plt is None:
        raise RuntimeError("matplotlib is required to render figures")
    if not pareto_rows:
        return

    _apply_pub_rcparams()
    tasks = sorted({str(r["task"]) for r in pareto_rows})
    n_tasks = len(tasks)
    has_energy = any(_is_finite(r.get("energy_kj_per_ep")) for r in pareto_rows)
    has_vram = any(_is_finite(r.get("peak_vram_gb")) for r in pareto_rows)

    fig, axes = plt.subplots(
        n_tasks,
        2,
        figsize=(12.8, max(4.9, 4.4 * n_tasks)),
        facecolor="#FFFFFF",
        sharey="row",
        squeeze=False,
    )

    families_seen: set[str] = set()
    sizes_seen: set[str] = set()
    energy_methods_seen: set[str] = set()

    for row_i, task in enumerate(tasks):
        t_rows = [r for r in pareto_rows if str(r["task"]) == task]
        ax_t = axes[row_i, 0]
        ax_e = axes[row_i, 1]
        _style_pub_ax(ax_t)
        _style_pub_ax(ax_e)

        # Panel A: Final Reward vs Planning Time (s)
        valid_t = [r for r in t_rows if _is_finite(r.get("plan_s_mean")) and _is_finite(r.get("final_reward_mean"))]
        if valid_t:
            xs_t = [float(r["plan_s_mean"]) for r in valid_t]
            use_log_t = min(xs_t) > 0 and (max(xs_t) / min(xs_t) >= 3.5)
            if use_log_t:
                _configure_clean_log_xaxis(ax_t, xs_t)
            else:
                span = max(max(xs_t) - min(xs_t), 1.0)
                ax_t.set_xlim(max(0.0, min(xs_t) - 0.10 * span), max(xs_t) + 0.25 * span)

            # Task-wide monotonic Pareto frontier line (sorted by ascending time)
            p_pts = sorted(
                [r for r in valid_t if r.get("is_pareto_time_task", r.get("is_pareto_time"))],
                key=lambda r: float(r["plan_s_mean"]),
            )
            if len(p_pts) >= 2:
                ax_t.plot(
                    [float(r["plan_s_mean"]) for r in p_pts],
                    [float(r["final_reward_mean"]) for r in p_pts],
                    color=INK_DARK,
                    ls="--",
                    lw=1.35,
                    alpha=0.65,
                    zorder=2,
                )

            x_hi_t = max(xs_t)
            for pt_i, r in enumerate(sorted(valid_t, key=lambda x: float(x["plan_s_mean"]))):
                fam = str(r["planner_family"])
                sz = str(r["size"]).lower()
                families_seen.add(fam)
                sizes_seen.add(sz)
                col = PLANNER_FAMILY_COLORS.get(fam, "#475569")
                mk = SCALE_MARKERS.get(sz, "o")
                x_val = float(r["plan_s_mean"])
                y_val = float(r["final_reward_mean"])
                is_par = bool(r.get("is_pareto_time_task", r.get("is_pareto_time")))
                ax_t.scatter(
                    [x_val],
                    [y_val],
                    color=col,
                    marker=mk,
                    s=115 if is_par else 76,
                    edgecolor=INK_DARK if is_par else "#FFFFFF",
                    linewidth=1.3 if is_par else 0.7,
                    alpha=0.95 if is_par else 0.78,
                    zorder=5 if is_par else 4,
                )
                near_right = x_val >= (x_hi_t * 0.80) and len(valid_t) > 1
                dx_off = -7 if near_right else 6
                ha_align = "right" if near_right else "left"
                dy_off = 5 if (pt_i % 2 == 0) else -11
                ax_t.annotate(
                    f"{r['planner']} ({sz})",
                    (x_val, y_val),
                    xytext=(dx_off, dy_off),
                    textcoords="offset points",
                    ha=ha_align,
                    fontsize=7.8,
                    color=INK_DARK if is_par else INK_MUTED,
                    fontweight="bold" if is_par else "normal",
                )

        ax_t.set_xlabel("Planning time per episode (s)", color=INK_DARK)
        ax_t.set_ylabel(f"{task.capitalize()} — Final Reward", color=INK_DARK)
        ax_t.set_title(f"{task.upper()} · A. Reward vs. Planning Latency", color=INK_DARK, pad=8)

        # Panel B: Final Reward vs Energy (kJ) [with bubble size = Peak VRAM] or Peak VRAM (GB)
        x_key_b = "energy_kj_per_ep" if has_energy else "peak_vram_gb"
        p_flag_b = "is_pareto_energy_task" if has_energy else "is_pareto_vram_task"
        p_fallback_b = "is_pareto_energy" if has_energy else "is_pareto_vram"
        valid_b = [r for r in t_rows if _is_finite(r.get(x_key_b)) and _is_finite(r.get("final_reward_mean"))]

        if valid_b:
            xs_b = [float(r[x_key_b]) for r in valid_b]
            use_log_b = min(xs_b) > 0 and (max(xs_b) / min(xs_b) >= 3.5)
            if use_log_b:
                _configure_clean_log_xaxis(ax_e, xs_b)
            else:
                span = max(max(xs_b) - min(xs_b), 1.0)
                ax_e.set_xlim(max(0.0, min(xs_b) - 0.10 * span), max(xs_b) + 0.28 * span)

            p_pts_b = sorted(
                [r for r in valid_b if r.get(p_flag_b, r.get(p_fallback_b))],
                key=lambda r: float(r[x_key_b]),
            )
            if len(p_pts_b) >= 2:
                ax_e.plot(
                    [float(r[x_key_b]) for r in p_pts_b],
                    [float(r["final_reward_mean"]) for r in p_pts_b],
                    color=INK_DARK,
                    ls="--",
                    lw=1.35,
                    alpha=0.65,
                    zorder=2,
                )

            vram_vals = [float(r["peak_vram_gb"]) for r in valid_b if _is_finite(r.get("peak_vram_gb"))]
            v_min = min(vram_vals) if vram_vals else 1.0
            v_max = max(vram_vals) if vram_vals else 1.0
            x_hi_b = max(xs_b)

            for pt_i, r in enumerate(sorted(valid_b, key=lambda x: float(x[x_key_b]))):
                fam = str(r["planner_family"])
                sz = str(r["size"]).lower()
                families_seen.add(fam)
                sizes_seen.add(sz)
                if r.get("energy_method") and r["energy_method"] != "none":
                    energy_methods_seen.add(str(r["energy_method"]))
                col = PLANNER_FAMILY_COLORS.get(fam, "#475569")
                mk = SCALE_MARKERS.get(sz, "o")
                x_val = float(r[x_key_b])
                y_val = float(r["final_reward_mean"])
                is_par = bool(r.get(p_flag_b, r.get(p_fallback_b)))

                if has_energy and has_vram and _is_finite(r.get("peak_vram_gb")):
                    frac = (float(r["peak_vram_gb"]) - v_min) / max(v_max - v_min, 1e-6)
                    sz_pt = 75.0 + 185.0 * frac
                else:
                    sz_pt = 115.0 if is_par else 76.0

                ax_e.scatter(
                    [x_val],
                    [y_val],
                    color=col,
                    marker=mk,
                    s=sz_pt,
                    edgecolor=INK_DARK if is_par else "#FFFFFF",
                    linewidth=1.3 if is_par else 0.7,
                    alpha=0.92 if is_par else 0.76,
                    zorder=5 if is_par else 4,
                )
                vram_tag = f", {r['peak_vram_gb']:.1f} GB" if (has_energy and _is_finite(r.get("peak_vram_gb"))) else ""
                near_right = x_val >= (x_hi_b * 0.80) and len(valid_b) > 1
                dx_off = -9 if near_right else 7
                ha_align = "right" if near_right else "left"
                dy_off = 5 if (pt_i % 2 == 0) else -12
                ax_e.annotate(
                    f"{r['planner']} ({sz}{vram_tag})",
                    (x_val, y_val),
                    xytext=(dx_off, dy_off),
                    textcoords="offset points",
                    ha=ha_align,
                    fontsize=7.6,
                    color=INK_DARK if is_par else INK_MUTED,
                    fontweight="bold" if is_par else "normal",
                )

        if has_energy:
            ax_e.set_xlabel("GPU Energy per episode (kJ)", color=INK_DARK)
            title_b = f"{task.upper()} · B. Reward vs. Energy" + (" (size ∝ Peak VRAM)" if has_vram else "")
        else:
            ax_e.set_xlabel("Peak GPU VRAM (GB)", color=INK_DARK)
            title_b = f"{task.upper()} · B. Reward vs. Peak VRAM"
        ax_e.set_title(title_b, color=INK_DARK, pad=8)

    # Unified legend below panels
    handles: list[Any] = []
    for fam in sorted(families_seen):
        handles.append(
            mlines.Line2D([], [], color=PLANNER_FAMILY_COLORS.get(fam, "#475569"), lw=0, marker="o", ms=7.2, label=fam)
        )
    for sz in sorted(sizes_seen, key=_size_sort_key):
        handles.append(
            mlines.Line2D(
                [],
                [],
                color=INK_DARK,
                lw=0,
                marker=SCALE_MARKERS.get(sz, "o"),
                ms=6.8,
                mfc="#FFFFFF",
                mec=INK_DARK,
                label=f"wm-{sz.upper()}",
            )
        )
    handles.append(mlines.Line2D([], [], color=INK_DARK, ls="--", lw=1.4, label="Pareto frontier"))

    method_note = f" [Energy: {', '.join(sorted(energy_methods_seen))}]" if energy_methods_seen else ""
    fig.suptitle(
        f"EffAI Closed-Loop Pareto Frontier: Control Quality vs. Time, Energy & VRAM{method_note}",
        fontsize=11.8,
        fontweight="bold",
        color=INK_DARK,
        y=0.968,
    )
    ncol = min(len(handles), 6)
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=ncol,
        fontsize=8.5,
        frameon=False,
    )
    fig.tight_layout(rect=[0.01, 0.08, 0.99, 0.935])

    out_png_p = Path(out_png)
    out_png_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png_p, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    if out_pdf is not None:
        out_pdf_p = Path(out_pdf)
        out_pdf_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf_p, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)


# ── Programmatic CSV, LaTeX (IEEEtran Booktabs), and Markdown Emitters ──────────────────────────────────


def write_dict_csv(rows: Sequence[dict[str, Any]], columns: Sequence[str], out_csv: str | Path) -> None:
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out_r = {}
            for c in columns:
                v = r.get(c)
                if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                    out_r[c] = ""
                else:
                    out_r[c] = "" if v is None else v
            w.writerow(out_r)


def render_hardware_latex(
    hw_rows: Sequence[dict[str, Any]],
    dyn_stat_report: dict[str, Any],
    pareto_rows: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Emit booktabs IEEEtran-ready LaTeX tables with zero hand-typed numbers."""
    blocks: list[str] = [
        "% Auto-generated by scripts/analyze_effai_telemetry.py — DO NOT EDIT NUMBERS BY HAND.",
        "% Requires \\usepackage{booktabs} in IEEEtran preamble.",
        "",
    ]

    if hw_rows:
        blocks.extend(
            [
                "\\begin{table*}[t]",
                "  \\centering",
                "  \\scriptsize",
                "  \\caption{\\textbf{EffAI Cross-Hardware Wave 0 Predictor Batch Saturation, Compilation Speedup, and OOM Wall.} "
                "Single-call \\texttt{wm.step} median latency (ms), amortized $H=1$ rollout latency (ms/rollout), "
                "peak VRAM (GB), projected compiled \\texttt{CEM-Official} episode wall clock (s), and peak VRAM ratio "
                "($\\text{CEM}_{B^*_{\\text{CEM}}} / \\text{Ray-GN}_{B=6}$).}",
                "  \\label{tab:effai_hardware_saturation}",
                "  \\begin{tabular}{@{}lllrrrrrrrrrrr@{}}",
                "    \\toprule",
                "    Profile & Size & Mode & $B_{\\max}$ & $B_{\\text{OOM}}$ & $B^*$ & "
                "$t_{B=1}$ & $t_{B=8}$ & $t_{B^*}$ & Sp.$@B^*$ & VRAM$_{B^*}$ & $H1/\\text{roll}_{B^*}$ & CEM-Off (s) & VRAM$\\times$ \\\\",
                "    \\midrule",
            ]
        )
        for r in hw_rows:
            vram_gb = (
                float(r["vram_mb@B_star"]) / 1000.0 if _is_finite(r.get("vram_mb@B_star")) else float("nan")
            )
            sp_str = f"{_fmt(r.get('compile_speedup@B_star'), '.2f')}$\\times$" if _is_finite(r.get("compile_speedup@B_star")) else "---"
            vr_str = f"{_fmt(r.get('cem_to_raygn_vram_ratio'), '.2f')}$\\times$" if _is_finite(r.get("cem_to_raygn_vram_ratio")) else "---"
            blocks.append(
                f"    \\texttt{{{_tex_escape(r['profile'])}}} & \\texttt{{{_tex_escape(r['size'])}}} & "
                f"{_tex_escape(r['mode'])} & {_fmt_int(r.get('B_max_fit'))} & {_fmt_int(r.get('B_oom'))} & "
                f"{_fmt_int(r.get('B_star'))} & {_fmt(r.get('step_ms@B1'), '.2f')} & "
                f"{_fmt(r.get('step_ms@B8'), '.2f')} & {_fmt(r.get('step_ms@B_star'), '.1f')} & "
                f"{sp_str} & {_fmt(vram_gb, '.1f')} & {_fmt(r.get('h1_ms_per_rollout@B_star'), '.3f')} & "
                f"{_fmt(r.get('proj_cem_official_s'), '.1f')} & {vr_str} \\\\"
            )
        blocks.extend(
            [
                "    \\bottomrule",
                "  \\end{tabular}",
                "\\end{table*}",
                "",
            ]
        )

    for idx, pair in enumerate(dyn_stat_report.get("pairs", [])):
        if not pair.get("per_size"):
            continue
        blocks.extend(
            [
                "\\begin{table}[t]",
                "  \\centering",
                "  \\scriptsize",
                f"  \\caption{{\\textbf{{Dynamic vs.\\ Static \\texttt{{torch.compile}} on {_tex_escape(pair['gpu_name'])} ({_tex_escape(pair['precision'])}).}} "
                f"Speedup $>1.0\\times$ indicates static shapes (\\texttt{{{_tex_escape(pair['static_profile'])}}}) outperform dynamic shapes "
                f"(\\texttt{{{_tex_escape(pair['dynamic_profile'])}}}).}}",
                f"  \\label{{tab:effai_dyn_vs_stat_{idx}}}",
                "  \\begin{tabular}{@{}lrrrrrrr@{}}",
                "    \\toprule",
                "    Size & $B_{\\max}$ & Sp.$@B8$ & Sp.$@B_{\\max}$ & CEM$_{\\text{dyn}}$ (s) & CEM$_{\\text{stat}}$ (s) & Warmup (d/s, s) & Verdict \\\\",
                "    \\midrule",
            ]
        )
        for sr in pair["per_size"]:
            sp8 = f"{_fmt(sr.get('speedup_stat_vs_dyn@B8'), '.3f')}$\\times$" if _is_finite(sr.get("speedup_stat_vs_dyn@B8")) else "---"
            spm = f"{_fmt(sr.get('speedup_stat_vs_dyn@max_common_B'), '.3f')}$\\times$" if _is_finite(sr.get("speedup_stat_vs_dyn@max_common_B")) else "---"
            warm_str = f"{_fmt(sr.get('total_warmup_dyn_s'), '.1f')}/{_fmt(sr.get('total_warmup_stat_s'), '.1f')}"
            blocks.append(
                f"    \\texttt{{{_tex_escape(sr['size'])}}} & {_fmt_int(sr.get('largest_common_batch'))} & "
                f"{sp8} & {spm} & {_fmt(sr.get('proj_cem_official_dyn_s'), '.1f')} & "
                f"{_fmt(sr.get('proj_cem_official_stat_s'), '.1f')} & {warm_str} & "
                f"\\texttt{{{_tex_escape(sr['verdict'])}}} \\\\"
            )
        blocks.extend(
            [
                "    \\bottomrule",
                "  \\end{tabular}",
                "\\end{table}",
                "",
            ]
        )

    if pareto_rows:
        blocks.extend(
            [
                "\\begin{table*}[t]",
                "  \\centering",
                "  \\scriptsize",
                "  \\caption{\\textbf{EffAI Closed-Loop Control Quality, Latency, VRAM, and Energy Efficiency.} "
                "Energy/ep uses exact \\texttt{nvidia-smi} timestamp-window trapezoidal integration when \\texttt{plan\\_log.jsonl} "
                "overlaps telemetry, or active-phase mean GPU wattage $\\times$ logged \\texttt{plan\\_s} (indicated in Method).}",
                "  \\label{tab:effai_pareto_energy}",
                "  \\begin{tabular}{@{}lllrrrrrrrrl@{}}",
                "    \\toprule",
                "    Task & Size & Planner & Reward & Plan (s) & VRAM (GB) & Power (W) & Energy (J) & mJ/roll & Rew/kJ & Rew/s & Method \\\\",
                "    \\midrule",
            ]
        )
        for r in pareto_rows:
            rew_per_kj = (
                float(r["reward_per_joule"]) * 1000.0 if _is_finite(r.get("reward_per_joule")) else float("nan")
            )
            blocks.append(
                f"    \\texttt{{{_tex_escape(r['task'])}}} & \\texttt{{{_tex_escape(r['size'])}}} & "
                f"\\texttt{{{_tex_escape(r['planner'])}}} & {_fmt(r.get('final_reward_mean'), '.3f')} & "
                f"{_fmt(r.get('plan_s_mean'), '.2f')} & {_fmt(r.get('peak_vram_gb'), '.2f')} & "
                f"{_fmt(r.get('power_w_used'), '.1f')} & {_fmt(r.get('energy_j_per_ep'), ',.1f')} & "
                f"{_fmt(r.get('mj_per_rollout'), '.1f')} & {_fmt(rew_per_kj, '.3f')} & "
                f"{_fmt(r.get('reward_per_second'), '.4f')} & \\texttt{{{_tex_escape(r['energy_method'])}}} \\\\"
            )
        blocks.extend(
            [
                "    \\bottomrule",
                "  \\end{tabular}",
                "\\end{table*}",
                "",
            ]
        )

    return "\n".join(blocks)


def render_report_snippet_md(
    hw_rows: Sequence[dict[str, Any]],
    dyn_stat_report: dict[str, Any],
    telemetry_summaries: dict[str, dict[str, Any]],
    pareto_rows: Sequence[dict[str, Any]] | None = None,
    extra_comparisons: dict[str, Any] | None = None,
) -> str:
    """Render concise, scientifically honest Markdown report snippet with explicit units & provenance."""
    lines: list[str] = ["# EffAI Hardware Efficiency, Telemetry & Energy Report", ""]

    if hw_rows:
        lines.extend(
            [
                "## 1. Cross-Hardware Wave 0 Saturation & OOM Wall",
                "",
                "| Profile | GPU | Prec | Size | Mode | B_max | B_oom | B* | step@B1 (ms) | step@B8 (ms) | step@B16 (ms) | step@B* (ms) | Sp@B1 | Sp@B8 | Sp@B* | VRAM@B8 (MB) | VRAM@B* (MB) | H1 ms/roll@B* | CEM-Off (s) | Ray-GN (s) | CEM/RayGN VRAM |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in hw_rows:
            lines.append(
                f"| `{r['profile']}` | {r['gpu_name']} | `{r['precision']}` | `{r['size']}` | `{r['mode']}` | "
                f"{_fmt_int(r['B_max_fit'])} | {_fmt_int(r['B_oom'])} | {_fmt_int(r['B_star'])} | "
                f"{_fmt(r['step_ms@B1'], '.2f')} | {_fmt(r['step_ms@B8'], '.2f')} | {_fmt(r['step_ms@B16'], '.2f')} | "
                f"{_fmt(r['step_ms@B_star'], '.2f')} | {_fmt_x(r['compile_speedup@B1'], '.2f')} | "
                f"{_fmt_x(r['compile_speedup@B8'], '.2f')} | {_fmt_x(r['compile_speedup@B_star'], '.2f')} | "
                f"{_fmt(r['vram_mb@B8'], ',.0f')} | {_fmt(r['vram_mb@B_star'], ',.0f')} | "
                f"{_fmt(r['h1_ms_per_rollout@B_star'], '.3f')} | {_fmt(r['proj_cem_official_s'], '.2f')} | "
                f"{_fmt(r['proj_ray_gn_s'], '.2f')} | {_fmt_x(r['cem_to_raygn_vram_ratio'], '.2f')} |"
            )
        lines.append("")

    if dyn_stat_report.get("pairs"):
        lines.extend(["## 2. Dynamic vs. Static `torch.compile` (`dynamic=True` vs `dynamic=False`)", ""])
        for pair in dyn_stat_report["pairs"]:
            lines.append(
                f"### {pair['gpu_name']} (`{pair['precision']}`): `{pair['dynamic_profile']}` vs `{pair['static_profile']}`"
            )
            lines.append("")
            lines.append(
                "| Size | Largest Common B | Speedup@B1 | Speedup@B8 | Speedup@B16 | Speedup@MaxB | CEM-Off dyn (s) | CEM-Off stat (s) | CEM-Off Speedup | Warmup dyn/stat (s) | Verdict |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for sr in pair["per_size"]:
                lines.append(
                    f"| `{sr['size']}` | {_fmt_int(sr['largest_common_batch'])} | "
                    f"{_fmt_x(sr['speedup_stat_vs_dyn@B1'], '.3f')} | {_fmt_x(sr['speedup_stat_vs_dyn@B8'], '.3f')} | "
                    f"{_fmt_x(sr['speedup_stat_vs_dyn@B16'], '.3f')} | {_fmt_x(sr['speedup_stat_vs_dyn@max_common_B'], '.3f')} | "
                    f"{_fmt(sr['proj_cem_official_dyn_s'], '.2f')} | {_fmt(sr['proj_cem_official_stat_s'], '.2f')} | "
                    f"{_fmt_x(sr['proj_cem_official_speedup_stat_vs_dyn'], '.3f')} | "
                    f"{_fmt(sr['total_warmup_dyn_s'], '.1f')} / {_fmt(sr['total_warmup_stat_s'], '.1f')} | `{sr['verdict']}` |"
                )
            lines.append("")

    if telemetry_summaries:
        lines.extend(
            [
                "## 3. Live GPU Power, Energy & Utilization Telemetry (`nvidia-smi`)",
                "",
                "| Label | Files | GPUs | Duration (s) | Active (s) | Idle p10 (W) | Active Mean (W) | Active p95 (W) | Peak (W) | Total Energy (kJ) | Active Energy (kJ) | Mean SM (%) | p95 SM (%) | Mean Mem (%) | Peak VRAM (MiB / %) | Peak Temp (C) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for lbl, s in telemetry_summaries.items():
            tot_kj = s["total_energy_j"] / 1000.0 if _is_finite(s.get("total_energy_j")) else float("nan")
            act_kj = s["active_energy_j"] / 1000.0 if _is_finite(s.get("active_energy_j")) else float("nan")
            vram_str = f"{_fmt(s.get('peak_vram_mib'), ',.0f')} ({_fmt(s.get('peak_vram_pct'), '.1f')}%)"
            lines.append(
                f"| `{lbl}` | {s['n_files']} | {s['n_gpus']} | {_fmt(s['duration_s'], '.1f')} | "
                f"{_fmt(s['active_duration_s'], '.1f')} | {_fmt(s['idle_power_w'], '.1f')} | "
                f"{_fmt(s['active_mean_power_w'], '.1f')} | {_fmt(s['active_p95_power_w'], '.1f')} | "
                f"{_fmt(s['peak_power_w'], '.1f')} | {_fmt(tot_kj, '.2f')} | {_fmt(act_kj, '.2f')} | "
                f"{_fmt(s['mean_sm_util_pct'], '.1f')} | {_fmt(s['p95_sm_util_pct'], '.1f')} | "
                f"{_fmt(s['mean_mem_util_pct'], '.1f')} | {vram_str} | {_fmt(s['peak_temp_c'], '.1f')} |"
            )
        lines.append("")

    if pareto_rows:
        lines.extend(
            [
                "## 4. Closed-Loop EffAI Energy, VRAM & Pareto Efficiency",
                "",
                "> **Attribution note:** `exact_window_trapezoid` integrates measured `nvidia-smi` power over exact per-call `[t_start, t_end]` windows from `plan_log.jsonl`; `active_power_x_plan_s` multiplies measured active-phase single-GPU wattage by exact logged `plan_s` when episode timestamps do not overlap telemetry logs.",
                "",
                "| Task | Size | Planner | Final Reward | Plan (s) | Peak VRAM (GB) | Power (W) | Energy/ep (J) | mJ/rollout | Rew/J | Rew/s | Pareto (T/E/V) | Energy Method |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for r in pareto_rows:
            p_tag = f"{'Y' if r['is_pareto_time'] else '-'}/{'Y' if r['is_pareto_energy'] else '-'}/{'Y' if r['is_pareto_vram'] else '-'}"
            lines.append(
                f"| `{r['task']}` | `{r['size']}` | `{r['planner']}` | {_fmt(r['final_reward_mean'], '.3f')} | "
                f"{_fmt(r['plan_s_mean'], '.2f')} | {_fmt(r['peak_vram_gb'], '.2f')} | "
                f"{_fmt(r['power_w_used'], '.1f')} | {_fmt(r['energy_j_per_ep'], ',.1f')} | "
                f"{_fmt(r['mj_per_rollout'], '.2f')} | {_fmt(r['reward_per_joule'], '.5f')} | "
                f"{_fmt(r['reward_per_second'], '.4f')} | `{p_tag}` | `{r['energy_method']}` |"
            )
        lines.append("")

    if extra_comparisons and (extra_comparisons.get("precision_pairs") or extra_comparisons.get("cross_gpu_pairs")):
        lines.extend(["## 5. Additional Cross-Precision & Cross-GPU Highlights", ""])
        for pp in extra_comparisons.get("precision_pairs", []):
            lines.append(f"- **Precision (`{pp['gpu_name']}`):** `{pp['profile_a']}` ({pp['precision_a']}) vs `{pp['profile_b']}` ({pp['precision_b']}):")
            for row in pp["rows"]:
                lines.append(
                    f"  - `wm-{row['size']}` ({row['mode']}): {row['a_ms_per_sample@B_star']:.4f} vs {row['b_ms_per_sample@B_star']:.4f} ms/sample "
                    f"({row['speedup_b_over_a']:.3f}x for `{pp['precision_b']}`)"
                )
        for gp in extra_comparisons.get("cross_gpu_pairs", []):
            lines.append(f"- **Cross-GPU:** `{gp['profile_a']}` ({gp['gpu_a']}) vs `{gp['profile_b']}` ({gp['gpu_b']}):")
            for row in gp["rows"]:
                lines.append(
                    f"  - `wm-{row['size']}` ({row['mode']}): {row['a_ms_per_sample@B_star']:.4f} vs {row['b_ms_per_sample@B_star']:.4f} ms/sample "
                    f"({row['speedup_b_over_a']:.2f}x speedup; B_max {row['a_B_max_fit']} -> {row['b_B_max_fit']})"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


# ── Orchestrator & CLI ──────────────────────────────────────────────────────────────────────────────────


def run_analysis(
    *,
    profile_specs: Sequence[str] = (),
    telemetry_specs: Sequence[str] = (),
    suite_summary: str | Path | None = None,
    suite_root: str | Path | None = None,
    out_dir: str | Path = "outputs/effai_analysis",
    gpu_index: int | None = None,
    telemetry_tz: str = "local",
    active_util_pct: float = 5.0,
    idle_power_threshold_w: float | None = None,
    min_overlap_frac: float = 0.80,
) -> dict[str, Any]:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Load hardware profiles
    profiles: dict[str, dict[str, Any]] = {}
    for spec in profile_specs:
        lbl, p = _parse_label_path(spec)
        profiles[lbl] = load_batch_profile(p)

    hw_rows, optimal_by_profile = build_cross_hardware_table(profiles) if profiles else ([], {})
    dyn_stat_report = compare_dynamic_vs_static(profiles, hw_rows) if profiles else {"pairs": []}
    extra_comparisons = compare_precision_and_hardware(hw_rows) if hw_rows else {"precision_pairs": [], "cross_gpu_pairs": []}

    # 2. Load GPU telemetry directories / files
    telemetry_summaries: dict[str, dict[str, Any]] = {}
    labeled_traces: list[tuple[str, GpuTelemetryTrace]] = []
    for spec in telemetry_specs:
        lbl, p = _parse_label_path(spec)
        t_sum, traces = load_telemetry_directory(
            p,
            label=lbl,
            gpu_index=gpu_index,
            tz=telemetry_tz,
            active_util_pct=active_util_pct,
            idle_power_threshold_w=idle_power_threshold_w,
        )
        telemetry_summaries[lbl] = t_sum
        for tr in traces:
            labeled_traces.append((lbl, tr))

    # 3. Optional Wave 2 closed-loop Pareto & Energy integration
    pareto_rows: list[dict[str, Any]] = []
    if suite_summary is not None:
        summary_rows = load_suite_summary_csv(suite_summary)
        run_dirs_map = discover_run_dirs_for_summary(suite_summary, suite_root=suite_root)
        pareto_rows = build_effai_pareto(
            summary_rows,
            telemetry_summaries,
            labeled_traces,
            run_dirs_by_key=run_dirs_map,
            min_overlap_frac=min_overlap_frac,
        )

    # 4. Write all programmatic outputs
    hw_csv = out_p / "effai_hardware_table.csv"
    write_dict_csv(hw_rows, HARDWARE_TABLE_COLUMNS, hw_csv)

    if pareto_rows:
        write_dict_csv(pareto_rows, PARETO_TABLE_COLUMNS, out_p / "effai_pareto_table.csv")

    tex_path = out_p / "effai_hardware_table.tex"
    tex_path.write_text(render_hardware_latex(hw_rows, dyn_stat_report, pareto_rows=pareto_rows or None), encoding="utf-8")

    md_path = out_p / "effai_report_snippet.md"
    md_path.write_text(
        render_report_snippet_md(
            hw_rows,
            dyn_stat_report,
            telemetry_summaries,
            pareto_rows=pareto_rows or None,
            extra_comparisons=extra_comparisons,
        ),
        encoding="utf-8",
    )

    figures_written: list[str] = []
    if plt is not None:
        if profiles:
            sat_png = out_p / "fig_effai_hardware_saturation.png"
            sat_pdf = out_p / "fig_effai_hardware_saturation.pdf"
            plot_hardware_saturation(profiles, sat_png, out_pdf=sat_pdf)
            figures_written.extend([str(sat_png), str(sat_pdf)])
        if pareto_rows:
            par_png = out_p / "fig_effai_pareto_energy_vram.png"
            par_pdf = out_p / "fig_effai_pareto_energy_vram.pdf"
            plot_effai_pareto(pareto_rows, par_png, out_pdf=par_pdf)
            figures_written.extend([str(par_png), str(par_pdf)])

    payload = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "out_dir": str(out_p.resolve()),
        "hardware_profiles": {
            "labels": list(profiles.keys()),
            "table": hw_rows,
            "optimal_batches": optimal_by_profile,
        },
        "dynamic_vs_static": dyn_stat_report,
        "extra_comparisons": extra_comparisons,
        "telemetry": telemetry_summaries,
        "pareto": pareto_rows,
        "figures": figures_written,
    }
    json_path = out_p / "effai_telemetry_summary.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(_json_sanitize(payload), fh, indent=2)

    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EffAI + OptimRL Hardware Saturation, GPU Power/Energy Telemetry, and Pareto Analyzer."
    )
    p.add_argument(
        "--profiles",
        nargs="*",
        default=[],
        help="Labeled Wave 0 batch_profile.json paths: label=path/to/batch_profile.json ...",
    )
    p.add_argument(
        "--telemetry-dirs",
        nargs="*",
        default=[],
        help="Labeled directories (walking gpu_telemetry_*.csv) or CSV files: label=path/to/dir ...",
    )
    p.add_argument(
        "--suite-summary",
        default=None,
        help="Optional path to Wave 2 summary_metrics.csv from scripts/analyze_final_results.py",
    )
    p.add_argument(
        "--suite-root",
        default=None,
        help="Optional Wave 2 runs root containing plan_log.jsonl files for exact timestamp-window integration",
    )
    p.add_argument(
        "--out-dir",
        default="outputs/effai_analysis",
        help="Output directory for CSV, LaTeX, JSON, Markdown, and 300 DPI figures",
    )
    p.add_argument(
        "--gpu-index",
        type=int,
        default=None,
        help="Optional GPU index filter for nvidia-smi telemetry CSVs (default: all GPUs)",
    )
    p.add_argument(
        "--telemetry-tz",
        default="local",
        help="Timezone for naive nvidia-smi timestamps ('local', 'UTC', '-04:00', or IANA tz)",
    )
    p.add_argument(
        "--active-util-pct",
        type=float,
        default=5.0,
        help="Minimum GPU SM utilization %% considered active (default: 5.0)",
    )
    p.add_argument(
        "--idle-power-threshold-w",
        type=float,
        default=None,
        help="Optional explicit active power draw threshold in Watts (default: p10 + max(15W, 15%% of p10))",
    )
    p.add_argument(
        "--min-overlap-frac",
        type=float,
        default=0.80,
        help="Minimum telemetry overlap fraction to use exact timestamp-window integration (default: 0.80)",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    res = run_analysis(
        profile_specs=args.profiles,
        telemetry_specs=args.telemetry_dirs,
        suite_summary=args.suite_summary,
        suite_root=args.suite_root,
        out_dir=args.out_dir,
        gpu_index=args.gpu_index,
        telemetry_tz=args.telemetry_tz,
        active_util_pct=args.active_util_pct,
        idle_power_threshold_w=args.idle_power_threshold_w,
        min_overlap_frac=args.min_overlap_frac,
    )
    print(
        f"[analyze_effai_telemetry] profiles={len(res['hardware_profiles']['labels'])}, "
        f"hw_rows={len(res['hardware_profiles']['table'])}, "
        f"telemetry_sets={len(res['telemetry'])}, "
        f"pareto_rows={len(res['pareto'])}, "
        f"figures={len(res['figures'])} -> {res['out_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
