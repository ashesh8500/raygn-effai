#!/usr/bin/env python3
"""Verify the core benchmark tables directly from data/ using only Python's standard library."""

from __future__ import annotations

import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    summ = load_csv("summary_metrics.csv")
    pareto = load_csv("effai_pareto_table.csv")
    wf = load_csv("waterfall_summary_metrics.csv")
    pw = json.loads((DATA / "pairwise_stats.json").read_text())
    rtx = json.loads((DATA / "rtx8000_quant_evidence.json").read_text())

    by_key = {(r["task"], r["size"], r["tag"]): r for r in summ}
    p_by_key = {(r["task"], r["size"], r["planner"]): r for r in pareto}
    comps = pw.get("comparisons", next(v for v in pw.values() if isinstance(v, list) and len(v) > 100))

    n_main = sum(int(r["n_episodes"]) for r in summ)
    n_wf = sum(int(r["n_episodes"]) for r in wf)
    print(f"Audited A100 episodes: {n_main} main + {n_wf} waterfall = {n_main + n_wf} total\n")

    print("=== 1. Matched 300M Reach on A100-40GB (n=20, compiled fp16) ===")
    order = [
        "300m_ray_gn_r030", "300m_cem3_r030", "300m_grid_oracle_r010",
        "300m_cem_official", "300m_gn_smooth", "300m_gn_ls_seq",
        "300m_lbfgs32_r010", "300m_cem128", "300m_gn_plain",
        "300m_gn_ls_backtrack", "300m_gn_tr",
    ]
    print(f"{'Planner':24s} {'Rollouts':>8s} {'r_T':>6s} {'d_T(cm)':>8s} {'t_st(s)':>8s} {'VRAM(GB)':>8s} {'E(kJ)':>8s} {'n_win':>5s}")
    for tag in order:
        r = by_key[("reach", "300m", tag)]
        p = p_by_key[("reach", "300m", tag)]
        print(
            f"{tag:24s} {float(r['eq_fwd_mean']):8.0f} {float(r['final_reward_mean']):6.3f} "
            f"{float(r['d_T_cm_mean']):8.2f} {float(r['plan_s_steady_mean']):8.1f} "
            f"{float(r['gpu_mem_peak_gb_mean']):8.2f} {float(p['energy_kj_per_ep']):8.2f} "
            f"{p['n_episodes_window_matched']:>5s}"
        )

    def get_pholm(task: str, size: str, a: str, b: str) -> float:
        for c in comps:
            if c.get("metric") == "final_reward" and c["task"] == task and c["size"] == size:
                if {c["planner_a"], c["planner_b"]} == {a, b}:
                    return float(c["p_holm"])
        return float("nan")

    print("\n=== 2. 8-Scale Reach & 4-Scale ObjectReach Crossover (A100-40GB, n=20/cell) ===")
    print(f"{'Task':8s} {'Scale':5s} {'CEM r_T':>8s} {'Ray r_T':>8s} {'CEM t_st':>9s} {'Ray t_st':>9s} {'Speedup':>8s} {'VRAM (C/R)':>11s} {'p_Holm':>8s}")
    rows = [
        ("reach", sz, f"{sz}_cem128", f"{sz}_ray_gn_r030")
        for sz in ("22m", "50m", "100m", "300m", "1b", "2b", "4b", "8b")
    ] + [
        ("objreach", "300m", "300m_cem128", "300m_ray_gn_patch_r010"),
        ("objreach", "1b", "1b_cem128", "1b_ray_gn_r010"),
        ("objreach", "4b", "4b_cem128", "4b_ray_gn_patch_r010"),
        ("objreach", "8b", "8b_cem128", "8b_ray_gn_patch_r010"),
    ]
    for task, sz, ctag, rtag in rows:
        c, g = by_key[(task, sz, ctag)], by_key[(task, sz, rtag)]
        ct, gt = float(c["plan_s_steady_mean"]), float(g["plan_s_steady_mean"])
        ph = get_pholm(task, sz, ctag, rtag)
        print(
            f"{task:8s} {sz:5s} {float(c['final_reward_mean']):8.3f} {float(g['final_reward_mean']):8.3f} "
            f"{ct:9.1f} {gt:9.1f} {ct / gt:7.2f}x "
            f"{float(c['gpu_mem_peak_gb_mean']):4.1f}/{float(g['gpu_mem_peak_gb_mean']):4.1f}   {ph:8.4g}"
        )

    print("\n=== 3. Separate Quadro RTX 8000 B=6 Kernel Profile (PackedW4Linear vs FP16) ===")
    for sz in ("300m", "1b"):
        m = rtx["wave3"]["models"][sz]
        for mode, lbl in (("fp16_eager", "FP16"), ("packed_w4_triton", "Packed W4")):
            b6 = m[mode]["6"]
            pct = b6["profiler"]["buckets_pct_of_cuda"]
            mb = m["fp16_tensor_mb"] if mode == "fp16_eager" else m["packed_w4_tensor_mb"]
            print(
                f"{sz.upper():4s} {lbl:9s}  wt={mb:7.1f} MB  peak={b6['peak_gb']:.2f} GiB  "
                f"step={b6['step_ms']:5.1f} ms  GEMM={pct['gemm']:4.1f}%  Norm/Act/RoPE={pct['norm_act_elem']:4.1f}%"
            )


if __name__ == "__main__":
    main()
