#!/usr/bin/env python3
"""Fast block-wise sequential causal GPTQ calibration for RoboJEPA (22M..1B).

Mathematically equivalent to rjq/quantization/gptq.py::calibrate_sequential (exact same
gptq_weight(), H = 2 X^T X in float64, percdamp=0.01, block_size=128, fixed original
symmetric scales, causal depth order), but caches block-boundary hidden states on CPU
between transformer blocks so 300M (24 blocks) and 1B (40 blocks) calibrate in minutes
instead of O(L^2) full-model passes.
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
import torch.nn.functional as _F  # noqa: E402

# Ensure Turing GQA compatibility for 1B predictor in fp32
if torch.cuda.is_available():
    _orig_sdpa = _F.scaled_dot_product_attention
    if not getattr(_orig_sdpa, "_gqa_turing_patched", False):
        def _sdpa_turing_gqa(q, k, v, *args, enable_gqa=False, **kwargs):
            if enable_gqa and q.shape[1] != k.shape[1]:
                groups = q.shape[1] // k.shape[1]
                k = k.repeat_interleave(groups, dim=1)
                v = v.repeat_interleave(groups, dim=1)
                enable_gqa = False
            return _orig_sdpa(q, k, v, *args, enable_gqa=enable_gqa, **kwargs)
        _sdpa_turing_gqa._gqa_turing_patched = True
        _F.scaled_dot_product_attention = _sdpa_turing_gqa

from rjq.analysis import compat  # noqa: E402
from rjq.analysis import rollout as R  # noqa: E402
from rjq.quantization import quantize as Q  # noqa: E402
from rjq.quantization.gptq import GPTQConfig, gptq_weight, reconstruction  # noqa: E402


class HessianAccumulator:
    """Fast Turing-friendly Gram accumulator: FP32 per-batch X^T X summed into FP64 H (15-20x faster on sm_75)."""

    def __init__(self, layer):
        n = layer.weight.shape[1]
        self.hessian = torch.zeros(n, n, device=layer.weight.device, dtype=torch.float64)
        self.tokens = 0

    @torch.no_grad()
    def __call__(self, _layer, inputs, _output):
        x = inputs[0].detach().reshape(-1, self.hessian.shape[0]).float()
        self.hessian.add_((x.T @ x).double(), alpha=2.0)
        self.tokens += x.shape[0]


class _StopForward(Exception):
    pass


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def _to_cuda(obj, device="cuda"):
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_cuda(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cuda(v, device) for v in obj)
    return obj


@torch.no_grad()
def quantize_single_layer(layer, name, acc, spec, cfg):
    original = layer.weight.detach().clone()
    rtn, _, scales = Q.quantize_weight(original, spec.bits, spec.granularity, spec.group_size)
    q_w = gptq_weight(original, acc.hessian, spec.bits, spec.granularity, spec.group_size, cfg)
    before = reconstruction(original, rtn, acc.hessian, acc.tokens)
    after = reconstruction(original, q_w, acc.hessian, acc.tokens)
    rep = {
        "bits": spec.bits,
        "shape": list(original.shape),
        "n_scales": int(scales.numel()),
        "tokens": int(acc.tokens),
        "rtn": before,
        "gptq": after,
        "reconstruction_gain": before["mse"] / max(after["mse"], 1e-30),
        "damping": float(cfg.percdamp * acc.hessian.diagonal().mean()),
    }
    layer.weight.copy_(q_w)
    return q_w.cpu().float(), rep


@torch.no_grad()
def calibrate_blockwise(wm, clips, batch_size, spec, cfg):
    predictor = wm.model
    modules = dict(predictor.named_modules())
    expected = Q.targets(predictor, spec)
    weights, report = {}, {}
    t0 = time.monotonic()

    # Step 1: Quantize predictor_embed via direct early-stop hook
    embed_name = "predictor_embed.weight"
    if embed_name in expected:
        layer = modules["predictor_embed"]
        acc = HessianAccumulator(layer)

        def _h_embed(_m, inp, _out):
            acc(_m, inp, _out)
            raise _StopForward

        h = layer.register_forward_hook(_h_embed)
        try:
            for batch in R.make_batches(wm, clips, "cuda", batch_size, "fp32"):
                try:
                    R.teacher_forced(wm, batch, "fp32")
                except _StopForward:
                    pass
        finally:
            h.remove()
        w_q, rep = quantize_single_layer(layer, embed_name, acc, spec, cfg)
        weights[embed_name] = w_q
        report[embed_name] = rep
        print(f"  [embed] gain={rep['reconstruction_gain']:.3f}x tokens={rep['tokens']} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Step 2: Capture inputs entering predictor_blocks[0] across all calibration batches
    cached_batches = []  # list of (x_cpu, kwargs_cpu)

    def _capture_b0(_m, args, kwargs):
        cached_batches.append((args[0].detach().cpu(), _to_cpu(kwargs)))
        raise _StopForward

    h0 = predictor.predictor_blocks[0].register_forward_pre_hook(_capture_b0, with_kwargs=True)
    try:
        for batch in R.make_batches(wm, clips, "cuda", batch_size, "fp32"):
            try:
                R.teacher_forced(wm, batch, "fp32")
            except _StopForward:
                pass
    finally:
        h0.remove()
    print(f"  Captured {len(cached_batches)} calibration batches at block 0 ({time.monotonic()-t0:.1f}s)", flush=True)

    # Step 3: Block-by-block causal GPTQ (only 1 block executed per stage!)
    n_blocks = len(predictor.predictor_blocks)
    for bi, blk in enumerate(predictor.predictor_blocks):
        prefix = f"predictor_blocks.{bi}."
        # Causal groups inside a block:
        #   - Attention input projection: [attn.qkv] OR [attn.q, attn.kv] (identical input -> 1 pass!)
        #   - Attention output projection: [attn.proj]
        #   - MLP fc1: [mlp.fc1]
        #   - MLP fc2: [mlp.fc2]
        attn_in = [n for n in (prefix + "attn.qkv.weight", prefix + "attn.q.weight", prefix + "attn.kv.weight") if n in expected]
        stages = [
            attn_in,
            [n for n in (prefix + "attn.proj.weight",) if n in expected],
            [n for n in (prefix + "mlp.fc1.weight",) if n in expected],
            [n for n in (prefix + "mlp.fc2.weight",) if n in expected],
        ]

        for stage_names in stages:
            if not stage_names:
                continue
            accs = {}
            hooks = []
            last_name = stage_names[-1]
            for nm in stage_names:
                mod = modules[nm.removesuffix(".weight")]
                acc = HessianAccumulator(mod)
                accs[nm] = (mod, acc)

                def _make_hook(a_obj, stop_here):
                    def _hk(_m, inp, _out):
                        a_obj(_m, inp, _out)
                        if stop_here:
                            raise _StopForward
                    return _hk

                hooks.append(mod.register_forward_hook(_make_hook(acc, nm == last_name)))
            try:
                for x_cpu, kw_cpu in cached_batches:
                    x_g = x_cpu.to("cuda", non_blocking=True)
                    kw_g = _to_cuda(kw_cpu, "cuda")
                    try:
                        blk(x_g, **kw_g)
                    except _StopForward:
                        pass
            finally:
                for hk in hooks:
                    hk.remove()

            for nm in stage_names:
                mod, acc = accs[nm]
                w_q, rep = quantize_single_layer(mod, nm, acc, spec, cfg)
                weights[nm] = w_q
                report[nm] = rep

        # Propagate cached hidden states ONCE through the fully quantized block bi
        next_batches = []
        for x_cpu, kw_cpu in cached_batches:
            x_g = x_cpu.to("cuda", non_blocking=True)
            kw_g = _to_cuda(kw_cpu, "cuda")
            y_g = blk(x_g, **kw_g)
            next_batches.append((y_g.detach().cpu(), kw_cpu))
        cached_batches = next_batches

        if bi % 4 == 0 or bi == n_blocks - 1:
            gains = [report[k]["reconstruction_gain"] for k in report if k.startswith(prefix)]
            mean_g = sum(gains) / max(len(gains), 1)
            print(f"  [block {bi:02d}/{n_blocks-1:02d}] mean_gain={mean_g:.3f}x elapsed={time.monotonic()-t0:.1f}s", flush=True)

    del cached_batches
    torch.cuda.empty_cache()

    # Step 4: Quantize predictor_proj via one exact full forward (1 pass across clips)
    proj_name = "predictor_proj.weight"
    if proj_name in expected:
        layer = modules["predictor_proj"]
        acc = HessianAccumulator(layer)

        def _h_proj(_m, inp, _out):
            acc(_m, inp, _out)
            raise _StopForward

        h = layer.register_forward_hook(_h_proj)
        try:
            for batch in R.make_batches(wm, clips, "cuda", batch_size, "fp32"):
                try:
                    R.teacher_forced(wm, batch, "fp32")
                except _StopForward:
                    pass
        finally:
            h.remove()
        w_q, rep = quantize_single_layer(layer, proj_name, acc, spec, cfg)
        weights[proj_name] = w_q
        report[proj_name] = rep
        print(f"  [head] gain={rep['reconstruction_gain']:.3f}x tokens={rep['tokens']} ({time.monotonic()-t0:.1f}s)", flush=True)

    if set(weights) != set(expected):
        missing = sorted(set(expected) - set(weights))
        raise RuntimeError(f"Incomplete GPTQ calibration; missing: {missing[:5]}")
    return weights, report, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=["22m", "50m", "100m", "300m", "1b"])
    ap.add_argument("--step-k", type=int, required=True)
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--granularity", default="group", choices=["channel", "group"])
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--n-clips", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--out-dir", default="/workspace/effai-waves/calib")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    os.environ.setdefault("UPSTREAM", "/workspace/robojepa-quant-20261118T043416Z/upstream/robo_jepa-f93106f5f4a451fd526d51778aa8ab7c852eb824")
    feat_path = Path("/workspace/robojepa-quant-20261118T043416Z/cache/features/calibration_n96_s42.pt")
    blob = torch.load(feat_path, map_location="cpu", weights_only=False)
    assert blob["split"] == "calibration"
    clips = blob["clips"][: args.n_clips]
    del blob

    compat.allow_math_sdpa()
    torch.backends.cuda.matmul.allow_tf32 = False
    models_dir = "/workspace/robojepa-planner-20261202/models"
    wm, ckpt_path = R.load_world_model(
        models_dir, args.size, args.step_k, f"{models_dir}/vjepa2_1_vitG_384.pt", "cuda"
    )
    wm.model.float()

    gs = args.group_size if args.granularity == "group" else 0
    spec = Q.QuantSpec(bits=args.bits, granularity=args.granularity, group_size=gs)
    cfg = GPTQConfig(percdamp=0.01, block_size=128)
    print(f"=== Fast Blockwise GPTQ: {args.tag} ({args.size}, {spec.name}, n_clips={args.n_clips}) ===", flush=True)

    torch.cuda.reset_peak_memory_stats()
    weights, report, elapsed = calibrate_blockwise(wm, clips, args.batch_size, spec, cfg)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"{args.tag}.pt"
    torch.save(weights, str(pt_path) + ".part")
    os.replace(str(pt_path) + ".part", pt_path)

    # Compute overall summary stats
    gains = [r["reconstruction_gain"] for r in report.values()]
    meta = {
        "tag": args.tag,
        "size": args.size,
        "step_k": args.step_k,
        "spec": Q.spec_dict(spec),
        "n_clips": args.n_clips,
        "n_tensors": len(weights),
        "median_reconstruction_gain": float(sorted(gains)[len(gains) // 2]),
        "min_reconstruction_gain": float(min(gains)),
        "max_reconstruction_gain": float(max(gains)),
        "seconds": round(elapsed, 2),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "weights_path": str(pt_path),
        "layers": report,
    }
    json_path = out_dir / f"{args.tag}.json"
    json_path.write_text(json.dumps(meta, indent=2))
    print(
        f"[DONE] {args.tag}: {len(weights)} tensors, median_gain={meta['median_reconstruction_gain']:.2f}x, "
        f"time={elapsed:.1f}s, peak={meta['peak_gb']:.2f} GB -> {pt_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
