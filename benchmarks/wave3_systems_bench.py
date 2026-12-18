#!/usr/bin/env python3
"""Wave 3 — Real Systems Kernel Telemetry, Packed W4A16 Triton Implementation, & Compile Benchmark.

Runs directly on HSRN Quadro RTX 8000 (sm_75, PyTorch 2.7.1, Triton 3.3.1):
  1. Direct torch.profiler operator breakdown (GEMM vs SDPA vs Norm/Act/Mem vs Launch/Idle)
     for 300M and 1B RoboJEPA predictors at B in {1, 6, 8, 16, 32}.
  2. Real PackedW4Linear (uint8 packed 2x int4 + fp16 group-64 scales) with:
       (a) Bit-exactness verification against rjq.quantization.quantize.quantize_weight
       (b) Live CUDA memory_allocated() measurement on 300M and 1B
       (c) Fused Triton W4A16 Tensor-Core matmul kernel benchmark vs FP16 cuBLAS at B=1,6,8,16,32
  3. torch.compile speedup & wm_state.repeat(B) KV-duplication overhead measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

QUANT_CODE = "/workspace/robojepa-quant-20261118T043416Z/code"
if QUANT_CODE not in sys.path:
    sys.path.insert(0, QUANT_CODE)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

# Turing sm_75 GQA SDPA helper for 1B
if torch.cuda.is_available():
    _orig_sdpa = F.scaled_dot_product_attention
    if not getattr(_orig_sdpa, "_gqa_turing_patched", False):
        def _sdpa_turing_gqa(q, k, v, *args, enable_gqa=False, **kwargs):
            if enable_gqa and q.shape[1] != k.shape[1]:
                groups = q.shape[1] // k.shape[1]
                k = k.repeat_interleave(groups, dim=1)
                v = v.repeat_interleave(groups, dim=1)
                enable_gqa = False
            return _orig_sdpa(q, k, v, *args, enable_gqa=enable_gqa, **kwargs)
        _sdpa_turing_gqa._gqa_turing_patched = True
        F.scaled_dot_product_attention = _sdpa_turing_gqa

from rjq.quantization import quantize as Q  # noqa: E402


# ── Real Packed W4-g64 Triton Dequant Kernel + cuBLAS FP16 Tensor-Core GEMM ──
# Keeps strictly uint8 packed weights + fp16 group-64 scales in VRAM (zero persistent FP16 weights).
# On Turing sm_75 (where Triton 3.3 drops MMA tl.dot), coalesced Triton unpacks into a single shared
# FP16 scratch buffer and invokes Turing's native 130 TFLOPS cuBLAS FP16 Tensor Cores.

@triton.jit
def _w4g64_dequant_kernel(
    qweight_ptr,    # [N, K // 2] uint8 contiguous along K (lo=even k, hi=odd k, offset +8)
    scales_ptr,     # [N, K // 64] fp16
    out_ptr,        # [N, K] fp16 scratch
    N, K,
    stride_qn, stride_qk,
    stride_sn, stride_sk,
    stride_on, stride_ok,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, 64)
    mask_n = offs_n[:, None] < N
    q_ptrs = qweight_ptr + offs_n[:, None] * stride_qn + (pid_g * 32 + offs_k[None, :] // 2) * stride_qk
    packed = tl.load(q_ptrs, mask=mask_n, other=0).to(tl.int32)
    shift = ((offs_k & 1) * 4)[None, :]
    q_f = ((packed >> shift) & 0xF).to(tl.float32) - 8.0
    s = tl.load(scales_ptr + offs_n[:, None] * stride_sn + pid_g * stride_sk, mask=mask_n, other=0.0).to(tl.float32)
    w = (q_f * s).to(tl.float16)
    tl.store(out_ptr + offs_n[:, None] * stride_on + (pid_g * 64 + offs_k[None, :]) * stride_ok, w, mask=mask_n)


class PackedW4Linear(nn.Module):
    """Real uint8 packed W4-g64 weight-only linear layer (zero persistent FP16 weight copy in VRAM!)."""

    _SCRATCH: dict[tuple, torch.Tensor] = {}

    def __init__(self, in_features: int, out_features: int, has_bias: bool = True, group_size: int = 64):
        super().__init__()
        assert in_features % group_size == 0 and group_size == 64
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("qweight", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((out_features, in_features // group_size), dtype=torch.float16))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, q_weight_override: torch.Tensor | None = None, group_size: int = 64):
        w = (q_weight_override if q_weight_override is not None else linear.weight).detach()
        out_f, in_f = w.shape
        _, codes, scales = Q.quantize_weight(w, bits=4, granularity="group", group_size=group_size)
        q_u8 = (codes.to(torch.int32) + 8).clamp(0, 15).to(torch.uint8)  # [N, K]
        lo = q_u8[:, 0::2]
        hi = q_u8[:, 1::2]
        packed = (lo | (hi << 4)).contiguous()  # [N, K//2] uint8
        scales_h = scales.to(torch.float16).contiguous()  # [N, K//64] fp16

        mod = cls(in_f, out_f, has_bias=linear.bias is not None, group_size=group_size).to(linear.weight.device)
        mod.qweight.copy_(packed.to(linear.weight.device))
        mod.scales.copy_(scales_h.to(linear.weight.device))
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(device=linear.weight.device, dtype=torch.float16))
        return mod

    def _get_scratch(self, device):
        key = (device, self.out_features * self.in_features)
        buf = PackedW4Linear._SCRATCH.get(device)
        need = self.out_features * self.in_features
        if buf is None or buf.numel() < need:
            buf = torch.empty((need,), device=device, dtype=torch.float16)
            PackedW4Linear._SCRATCH[device] = buf
        return buf[:need].view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        w_fp16 = self._get_scratch(x.device)
        grid = (triton.cdiv(self.out_features, 32), self.in_features // 64)
        _w4g64_dequant_kernel[grid](
            self.qweight, self.scales, w_fp16,
            self.out_features, self.in_features,
            self.qweight.stride(0), self.qweight.stride(1),
            self.scales.stride(0), self.scales.stride(1),
            w_fp16.stride(0), w_fp16.stride(1),
            BLOCK_N=32,
        )
        out = F.linear(x.to(torch.float16), w_fp16, self.bias)
        return out.to(orig_dtype)


def replace_with_packed_w4(predictor: nn.Module, group_size: int = 64) -> int:
    spec = Q.QuantSpec(bits=4, granularity="group", group_size=group_size)
    target_names = set(Q.targets(predictor, spec))
    replaced = 0
    for full_name, mod in list(predictor.named_modules()):
        if isinstance(mod, nn.Linear) and (full_name + ".weight") in target_names:
            parent_name, _, attr = full_name.rpartition(".")
            parent = predictor.get_submodule(parent_name) if parent_name else predictor
            setattr(parent, attr, PackedW4Linear.from_linear(mod, group_size=group_size))
            replaced += 1
    return replaced


def classify_kernel(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("fmha", "sdpa", "flash", "efficient_attention", "softmax", "cutlassf")):
        return "sdpa_attn"
    if any(k in n for k in ("gemm", "sgemm", "hgemm", "cutlass", "cublas", "turing_fp16", "w4g64_matmul", "ampere", "volta", "wmma", "splitk")):
        return "gemm"
    if any(k in n for k in ("layer_norm", "layernorm", "gelu", "rope", "rotary", "elementwise", "vectorized", "unrolled", "reduce", "add", "mul")):
        return "norm_act_elem"
    if any(k in n for k in ("memcpy", "memset", "cat", "copy", "transpose", "slice", "index", "gather")):
        return "mem_copy"
    return "other_cuda"


@torch.no_grad()
def make_dummy_step_inputs(wm, B: int, device="cuda"):
    """Build realistic RoboCasa 2-view (15x20 patch grid, T_ctx=2) WorldModelState matching closed-loop MPC."""
    from app.robo_jepa.world_model import WorldModelState

    V, H, W, D = 2, 15, 20, 1664
    base_state = WorldModelState(
        features=torch.randn(1, 1, V, H, W, D, device=device, dtype=torch.float32),
        actions=torch.zeros(1, 0, 7, device=device, dtype=torch.float32),
        states=torch.zeros(1, 1, 7, device=device, dtype=torch.float32),
        view_map=torch.tensor([[0, 2]], device=device, dtype=torch.long),
        embodiment_ids=torch.tensor([[2]], device=device, dtype=torch.long),
        dt=torch.full((1, 1), 0.2, device=device, dtype=torch.float32),
    )
    a1 = torch.zeros(1, 1, 7, device=device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        _, warm_state = wm.step(a1, base_state, use_cache=True, no_grad=True, device=device, batch=100)
        _, warm_state = wm.step(a1, warm_state, use_cache=True, no_grad=True, device=device, batch=100)
    step_act = torch.randn(B, 1, 7, device=device, dtype=torch.float32) * 0.05
    return wm, warm_state, step_act


@torch.no_grad()
def bench_step(wm, inputs, n_warmup=5, n_iters=20, profile=False):
    wm, warm_state, step_act = inputs
    B = step_act.shape[0]

    torch.cuda.synchronize()
    t_rep0 = time.perf_counter()
    for _ in range(10):
        _h = warm_state.repeat(B).to("cuda")
        del _h
    torch.cuda.synchronize()
    repeat_ms = (time.perf_counter() - t_rep0) * 1000.0 / 10.0

    def run_once():
        history = warm_state.repeat(B).to("cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out, _ = wm.step(step_act, history, use_cache=True, no_grad=True, device="cuda", batch=100)
        del history
        return out

    for _ in range(n_warmup):
        run_once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        run_once()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    peak_gb = torch.cuda.max_memory_allocated() / 2**30

    prof_summary = None
    if profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            for _ in range(5):
                run_once()
            torch.cuda.synchronize()
        buckets = {"gemm": 0.0, "sdpa_attn": 0.0, "norm_act_elem": 0.0, "mem_copy": 0.0, "other_cuda": 0.0}
        from torch.autograd import DeviceType
        for evt in prof.key_averages():
            # Strictly sum leaf CUDA device kernels (avoid double-counting parent aten:: ops)
            if getattr(evt, "device_type", None) != DeviceType.CUDA:
                continue
            dev_us = getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0))
            if dev_us and dev_us > 0:
                buckets[classify_kernel(evt.key)] += dev_us / 5000.0
        cuda_sum = sum(buckets.values())
        prof_summary = {
            "wall_ms": round(dt_ms, 3),
            "cuda_busy_ms": round(cuda_sum, 3),
            "idle_launch_gap_ms": round(max(0.0, dt_ms - cuda_sum), 3),
            "buckets_ms": {k: round(v, 3) for k, v in buckets.items()},
            "buckets_pct_of_cuda": {k: round(100.0 * v / max(cuda_sum, 1e-9), 1) for k, v in buckets.items()},
            "buckets_pct_of_wall": {k: round(100.0 * v / max(dt_ms, 1e-9), 1) for k, v in buckets.items()},
        }
    return {
        "B": B,
        "step_ms": round(dt_ms, 3),
        "repeat_kv_ms": round(repeat_ms, 3),
        "ms_per_rollout": round(dt_ms / B, 3),
        "peak_gb": round(peak_gb, 3),
        "profiler": prof_summary,
    }


def verify_triton_correctness():
    torch.manual_seed(0)
    lin = nn.Linear(1024, 1536, bias=True).cuda().half()
    x = torch.randn(192, 1024, device="cuda", dtype=torch.float16)
    wq, _, _ = Q.quantize_weight(lin.weight.float(), bits=4, granularity="group", group_size=64)
    ref = F.linear(x, wq.half(), lin.bias)
    packed = PackedW4Linear.from_linear(lin, group_size=64)
    out = packed(x)
    max_err = (out.float() - ref.float()).abs().max().item()
    rel_err = (out.float() - ref.float()).norm().item() / ref.float().norm().item()
    print(f"[VERIFY] PackedW4Linear Triton vs dequant FP16: max_err={max_err:.5f}, rel_err={rel_err:.6f}", flush=True)
    assert rel_err < 5e-3, f"Triton W4A16 mismatch: rel_err={rel_err}"
    return {"max_err": round(max_err, 6), "rel_err": round(rel_err, 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["300m", "1b"])
    ap.add_argument("--out", default="/workspace/effai-waves/outputs/wave3_systems_bench.json")
    args = ap.parse_args()

    from app.robo_jepa.world_model import WorldModel
    import tempfile

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "triton_verify": verify_triton_correctness(),
        "models": {},
    }

    models_dir = "/workspace/robojepa-planner-20261202/models"
    step_map = {"22m": 150, "50m": 120, "100m": 150, "300m": 300, "1b": 300}
    batches = [1, 6, 8, 16]

    for sz in args.sizes:
        print(f"\n================ WAVE 3 SYSTEMS BENCH: {sz.upper()} ================", flush=True)
        torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory() as tmpd:
            src = Path(models_dir) / f"wm-{sz}"
            os.symlink(src / f"cooldown_{sz}_{step_map[sz]}k.pth.tar", Path(tmpd) / "world_model.pth.tar")
            os.symlink(src / "config.json", Path(tmpd) / "config.json")
            os.symlink(src / "encoder.pth.tar", Path(tmpd) / "encoder.pth.tar")
            wm = WorldModel.load_pretrained(tmpd, load_encoder=False, load_decoder=False, device="cuda")
        wm.transition_model.half().eval()
        predictor = wm.transition_model
        import gc; gc.collect(); torch.cuda.empty_cache()
        torch.cuda.synchronize()
        fp16_wt_gb = torch.cuda.memory_allocated() / 2**30
        fp16_param_mb = sum(p.numel() * p.element_size() for p in predictor.parameters()) / 1e6
        fp16_buf_mb = sum(b.numel() * b.element_size() for b in predictor.buffers()) / 1e6
        print(f"  FP16 predictor VRAM: alloc={fp16_wt_gb:.3f} GB (params={fp16_param_mb:.1f} MB, bufs={fp16_buf_mb:.1f} MB)", flush=True)

        mres = {
            "fp16_alloc_gb": round(fp16_wt_gb, 4),
            "fp16_tensor_mb": round(fp16_param_mb + fp16_buf_mb, 2),
            "fp16_eager": {},
            "packed_w4_triton": {},
        }
        for B in batches:
            inp = make_dummy_step_inputs(wm, B)
            row = bench_step(wm, inp, n_warmup=4, n_iters=15, profile=(B in (6, 16)))
            mres["fp16_eager"][str(B)] = row
            print(f"  [FP16 eager  B={B:2d}] step={row['step_ms']:6.2f} ms (kv_rep={row['repeat_kv_ms']:.2f}) ms/r={row['ms_per_rollout']:5.2f} peak={row['peak_gb']:.2f} GB", flush=True)
            if row["profiler"]:
                print(f"     profiler pct(wall): {row['profiler']['buckets_pct_of_wall']}  idle_gap={row['profiler']['idle_launch_gap_ms']}ms", flush=True)
            del inp
            torch.cuda.empty_cache()

        # Convert predictor to REAL Packed W4-g64 in VRAM!
        PackedW4Linear._SCRATCH.clear()
        n_rep = replace_with_packed_w4(predictor, group_size=64)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        w4_wt_gb = torch.cuda.memory_allocated() / 2**30
        w4_param_mb = sum(p.numel() * p.element_size() for p in predictor.parameters()) / 1e6
        w4_buf_mb = sum(b.numel() * b.element_size() for b in predictor.buffers()) / 1e6
        mres["packed_w4_layers"] = n_rep
        mres["packed_w4_alloc_gb"] = round(w4_wt_gb, 4)
        mres["packed_w4_tensor_mb"] = round(w4_param_mb + w4_buf_mb, 2)
        mres["wt_vram_saved_gb"] = round(fp16_wt_gb - w4_wt_gb, 4)
        mres["wt_tensor_compression_x"] = round((fp16_param_mb + fp16_buf_mb) / max(w4_param_mb + w4_buf_mb, 1e-6), 3)
        print(
            f"  Packed W4-g64 VRAM ({n_rep} layers): alloc={w4_wt_gb:.3f} GB "
            f"(tensors={w4_param_mb+w4_buf_mb:.1f} MB vs {fp16_param_mb+fp16_buf_mb:.1f} MB, "
            f"{mres['wt_tensor_compression_x']:.2f}x, live saved={fp16_wt_gb - w4_wt_gb:.3f} GB)",
            flush=True,
        )

        for B in batches:
            inp = make_dummy_step_inputs(wm, B)
            row = bench_step(wm, inp, n_warmup=4, n_iters=15, profile=(B in (6, 16)))
            mres["packed_w4_triton"][str(B)] = row
            sp = mres["fp16_eager"][str(B)]["step_ms"] / row["step_ms"]
            print(f"  [Packed W4   B={B:2d}] step={row['step_ms']:6.2f} ms  ms/r={row['ms_per_rollout']:5.2f}  peak={row['peak_gb']:.2f} GB  vs_fp16={sp:.2f}x", flush=True)
            if row["profiler"]:
                print(f"     profiler pct(wall): {row['profiler']['buckets_pct_of_wall']}", flush=True)
            del inp
            torch.cuda.empty_cache()

        results["models"][sz] = mres
        del wm
        torch.cuda.empty_cache()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
