# Ray-GN Efficient AI Benchmarks

Lean reference repository containing the planners, compiler/kernel code, canonical task rosters, and audited CSV/JSON data ledgers needed to inspect and recreate the benchmarks in *Faster Test-Time Planning for Frozen Visual World Models: Geometry, Hardware Saturation, and Faithfulness Across 22M–8B Predictors*.

- **Author:** Ashesh Kaji (`ask9184@nyu.edu`)
- **Course:** Efficient AI Computing: Algorithm and Implementation (NYU CSCI-GA.3033 / ECE-GY 9483, Fall 2026)
- **Interactive Walkthrough:** [asheshkaji.com/raygn-effai](https://asheshkaji.com/raygn-effai/)

---

## Layout

```text
.
├── planners/          # Ray-GN, causal GN controls (Armijo/TR/SeqLS), cem_roofline, O(L)->O(1) KV-cache compile fix
├── benchmarks/        # A100 roofline profiler, H=1 probe, 22M–8B suite & stats/telemetry analyzers, RTX 8000 Triton W4 & GPTQ
├── setups/            # Canonical 20-setup rosters (reach.txt, objreach.txt, obstacle.txt, push.txt)
├── data/              # Audited CSV/JSON ledgers backing every number and comparison in the report
└── verify_ledgers.py  # Zero-dependency stdlib script reproducing the headline benchmark tables from data/
```

---

## 1. Verify Every Quoted Benchmark (No GPU, No Dependencies)

```bash
python3 verify_ledgers.py
```

Reads directly from `data/` to reproduce:
1. **300M Reach causal ablation & energy table** (`n = 20`, A100-40GB compiled fp16),
2. **8-scale Reach (`22M–8B`) & 4-scale ObjectReach (`300M–8B`) crossover** with Holm-adjusted Wilcoxon `p`-values,
3. **Separate Quadro RTX 8000 `B = 6` kernel profile** (`PackedW4Linear` Triton vs. FP16) and **simulated quantization sweep** (`300M` Ray-GN Reach, `n = 4`).

---

## 2. Recreating the Benchmarks on GPU

These planners and benchmark scripts run against the upstream frozen **RoboJEPA** (`22M–8B` checkpoints) and **RoboCasa** simulation environment (`export REPO=/path/to/robojepa`).

| Benchmark | Entry Point | Core Implementation | Output Ledger in `data/` |
|---|---|---|---|
| **A100 batch roofline & 40 GB OOM sweep (`22M–8B`, 134 pts)** | `benchmarks/profile_predictor_batches.py` | `planners/run_client.py` (`_t_off_buf` `O(1)` KV-cache compile patch) | `data/batch_profile_a100_all8.json`, `data/effai_hardware_table.csv` |
| **Offline `H=1` anti-goal & `±10 cm` clipping probes** | `benchmarks/probe_h1_wrist.py` | `planners/probe_geometry.py` | `data/h1_probe_{300m_1b,4b,8b}.csv` |
| **Closed-loop `22M–8B` suite (2,563 eps) & CEM waterfall (280 eps)** | `benchmarks/run_final_suite.py` | `planners/ray_gn.py`, `planners/classical_gn.py`, `planners/planners.py` (`cem_roofline`) | `data/summary_metrics.csv`, `data/waterfall_summary_metrics.csv` |
| **Paired Wilcoxon + Holm stats & 1 Hz GPU energy Pareto** | `benchmarks/analyze_final_results.py`, `benchmarks/analyze_effai_telemetry.py` | Paired setup-hash checks & 1 Hz `nvidia-smi` trapezoidal integration | `data/pairwise_stats.json`, `data/effai_pareto_table.csv`, `data/effai_telemetry_summary.json` |
| **Separate RTX 8000 `PackedW4Linear` Triton kernel & W8/W4/W3/GPTQ** | `benchmarks/wave3_systems_bench.py`, `benchmarks/calibrate_gptq_fast.py` | `@triton.jit` group-64 `uint8` unpack + shared FP16 scratch GEMM | `data/rtx8000_quant_evidence.json` |

### Key Environment Flags (`planners/run_client.py` & `planners/planners.py`)

- `PLAN_CEM_ROOFLINE=1` — enables GPU HBM2e KV replication and removes per-batch `gc.collect()` / `B=100` caps (`cem_roofline`).
- `PLAN_COMPILE=1` — applies the `O(L) -> O(1)` `cache._t_off_buf` patch and `specialize_int=False` before `torch.compile`.
- Canonical rosters in `setups/{reach,objreach,obstacle,push}.txt` lock identical `20`-setup pairings across all planners.

---

## Hardware Boundaries & Attribution

- **Hardware & timing separation:** A100-SXM4-40GB ledgers report peak VRAM in **decimal GB** (`max_memory_allocated / 1e9`), separate warm steady-state time `t_st` from episode-1 cold compile (`83–330 s`; `91–192 s` on Reach/ObjectReach), and record exact matched telemetry episode counts (`n_episodes_window_matched`) in `data/effai_pareto_table.csv`. Quadro RTX 8000 (`sm_75`) measurements live strictly in `data/rtx8000_quant_evidence.json` (decimal MB weight storage, binary GiB peak allocation).
- **Attribution:** The shared RoboCasa harness, canonical 20-setup rosters, baseline runs, and `ρ = 0.10 m` clipping diagnosis originate from a concurrent NYU ROB-GY 6323 group project (with J. Gupta, Y. Matarweh, S. Nilol, and M. Yan). Ray-GN, the `O(L)->O(1)` KV-cache compiler fix, `cem_roofline`, the `22M–8B` A100 saturation and 1 Hz energy suite, `PackedW4Linear` Triton kernel, RTX 8000 profiling, and quantization benchmarks are solo Efficient AI contributions.
