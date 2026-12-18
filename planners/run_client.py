"""Run the official policy_client.py with mpc_utils.cem swapped for planners.make_planner(PLANNER).

policy_client.py calls ``mpc_utils.cem(...)`` through the module, so replacing the attribute before the script
runs is enough; the official code stays untouched. Arguments are passed through unchanged.

    REPO=<robo_jepa clone> PLANNER=cem python planners/run_client.py <policy_client.py arguments>

Environment controls:
    DETERMINISTIC=1         (default; 0 turns it off) deterministic GPU kernels, so that a seed re-run gives the
                            same episode (with the per-call seeding in planners.make_planner).
    PLAN_COMPILE=0|1        (default 0) when 1, compiles the loaded predictor (wm.transition_model / wm.model)
                            uniformly via torch.compile BEFORE policy_client.py binds step_func = wm.step, so
                            ALL planners (including official cem) execute the exact same compiled predictor.
    PLAN_COMPILE_MODE       torch.compile mode (default "default"; "reduce-overhead" uses CUDA graphs which often
                            conflict with dynamic shapes or in-place KV-cache mutations).
    PLAN_COMPILE_DYNAMIC    "1" (default -> dynamic=True) or "0" (-> dynamic=False).
    PLAN_PRECISION          "auto" (default: "fp16" on pre-Ampere sm<80, "bf16" on Ampere+ sm>=80), or explicit
                            "fp16" / "bf16". Respects PLAN_FP32=1 (never re-enables disabled autocast).
"""

import datetime
import json
import os
import runpy
import sys

DETERMINISTIC = os.environ.get("DETERMINISTIC", "1") == "1"
if DETERMINISTIC:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cuBLAS reads it at its first use

import torch  # noqa: E402
import torch.nn.functional as _F  # noqa: E402

# ── Dynamo-traceable Turing / fp32 GQA SDPA patch ───────────────────────────────────────────────────────
# On pre-Ampere GPUs (e.g. Turing sm_75 RTX 8000), FlashAttention is unavailable and memory-efficient SDPA
# requires equal Q/KV head counts (enable_gqa=False). Expand KV heads for 1B+ GQA predictors bit-identically.
# The same holds on any GPU for fp32 inputs (PLAN_FP32=1): FlashAttention takes fp16/bf16 only, and the official
# attention() allows only Flash and memory-efficient kernels, so fp32 GQA would find no kernel at all.
# Kept as a top-level function with explicit parameters and no dynamic closures so TorchDynamo traces it cleanly
# without graph breaks.

_ORIG_SDPA = _F.scaled_dot_product_attention
_PRE_AMPERE = False
_F._robojepa_orig_sdpa = _ORIG_SDPA  # type: ignore[attr-defined]
_F._robojepa_pre_ampere = False  # type: ignore[attr-defined]


def _sdpa_turing_gqa(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    if enable_gqa and query.size(1) != key.size(1) and (
        torch.nn.functional._robojepa_pre_ampere or query.dtype == torch.float32
    ):
        groups = query.size(1) // key.size(1)
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
        enable_gqa = False
    return torch.nn.functional._robojepa_orig_sdpa(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


_sdpa_turing_gqa._gqa_turing_patched = True  # type: ignore[attr-defined]


def install_turing_gqa_patch(force_pre_ampere=None):
    """Install the Dynamo-safe Turing/fp32 GQA SDPA patch idempotently. Returns True if installed/active."""
    global _PRE_AMPERE, _ORIG_SDPA
    if force_pre_ampere is not None:
        _PRE_AMPERE = bool(force_pre_ampere)
    elif torch.cuda.is_available():
        _PRE_AMPERE = torch.cuda.get_device_capability()[0] < 8
    else:
        return False

    _F._robojepa_pre_ampere = _PRE_AMPERE  # type: ignore[attr-defined]
    # On Ampere+ (sm>=80) with fp16/bf16 (PLAN_FP32=0), native Flash/cuDNN GQA SDPA works directly;
    # skipping the Python wrapper avoids unnecessary Dynamo guards across runpy(__main__).
    if not _PRE_AMPERE and os.environ.get("PLAN_FP32", "1") == "0":
        return False

    cur = _F.scaled_dot_product_attention
    if not getattr(cur, "_gqa_turing_patched", False):
        _ORIG_SDPA = cur
        _F._robojepa_orig_sdpa = cur  # type: ignore[attr-defined]
        _F.scaled_dot_product_attention = _sdpa_turing_gqa
    return True


# ── Uniform predictor compilation & precision helpers ───────────────────────────────────────────────────


def _env_bool(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"{name}={raw!r}: expected 0/1 (or true/false)")


def resolve_precision(requested=None, capability=None):
    """Resolve PLAN_PRECISION ('auto', 'fp16', 'bf16') -> (label, torch.dtype)."""
    raw = requested if requested is not None else os.environ.get("PLAN_PRECISION", "auto")
    req = (raw or "auto").strip().lower()
    if req == "auto":
        if capability is None:
            capability = torch.cuda.get_device_capability() if torch.cuda.is_available() else (7, 5)
        if capability[0] >= 8:
            return "bf16", torch.bfloat16
        return "fp16", torch.float16
    if req in ("fp16", "float16", "half"):
        return "fp16", torch.float16
    if req in ("bf16", "bfloat16"):
        return "bf16", torch.bfloat16
    raise ValueError(f"Unsupported PLAN_PRECISION={raw!r}: expected 'auto', 'fp16', or 'bf16'")


_AUTODIFF_PLANNERS = frozenset({"lbfgs", "adam", "cem_lbfgs"})


def compile_config_from_env(capability=None):
    """Parse PLAN_COMPILE, PLAN_COMPILE_MODE, PLAN_COMPILE_DYNAMIC, and PLAN_PRECISION from env."""
    enabled = _env_bool("PLAN_COMPILE", default=False)
    mode = os.environ.get("PLAN_COMPILE_MODE", "default").strip() or "default"
    planner_name = (os.environ.get("PLANNER", "cem") or "cem").strip().lower()
    raw_dyn = os.environ.get("PLAN_COMPILE_DYNAMIC")
    auto_static_autodiff = False
    if raw_dyn is None or raw_dyn.strip() == "":
        if planner_name in _AUTODIFF_PLANNERS:
            dynamic = False
            auto_static_autodiff = True
        else:
            dynamic = True
    else:
        dynamic = _env_bool("PLAN_COMPILE_DYNAMIC", default=True)
    precision_env = os.environ.get("PLAN_PRECISION", "").strip()
    precision_explicit = bool(precision_env)
    precision_req = precision_env.lower() if precision_explicit else "auto"
    precision_resolved, amp_dtype = resolve_precision(precision_req, capability=capability)
    return {
        "enabled": enabled,
        "mode": mode,
        "dynamic": dynamic,
        "auto_static_autodiff": auto_static_autodiff,
        "precision_explicit": precision_explicit,
        "precision_requested": precision_req,
        "precision_resolved": precision_resolved,
        "amp_dtype": amp_dtype,
    }


def _get_cuda_autocast_dtype():
    try:
        return torch.get_autocast_dtype("cuda")
    except TypeError:
        return torch.get_autocast_gpu_dtype()


def unwrap_compiler_disable(wm):
    """Unwrap @torch.compiler.disable on WorldModel.step / batched_forward so inner torch.compile runs.

    Upstream WorldModel.step and WorldModel.batched_forward are decorated with ``@torch.compiler.disable``,
    which defaults to ``recursive=True`` in PyTorch and silently prevents a ``torch.compile``-wrapped
    ``wm.transition_model`` called inside ``wm.step`` from ever tracing or executing compiled graphs.
    Unwrapping only those outer orchestration methods leaves ``compute_new_pose`` disabled while letting
    ``wm.transition_model`` compile and execute identically for every planner (including official CEM).
    """
    unwrapped = []
    for attr in ("step", "batched_forward"):
        fn = getattr(wm, attr, None)
        if fn is None:
            continue
        orig = getattr(fn, "_torchdynamo_orig_callable", None) or getattr(fn, "__wrapped__", None)
        if orig is not None:
            setattr(wm, attr, orig.__get__(wm, type(wm)))
            unwrapped.append(attr)
    return unwrapped


def install_precision_override(wm, amp_dtype):
    """Switch active CUDA autocast dtype inside wm.forward without fighting PLAN_FP32=1 (enabled=False)."""
    if getattr(wm.forward, "_robojepa_precision_dtype", None) == amp_dtype:
        return False
    orig_forward = wm.forward

    def _forward_with_precision(*args, **kwargs):
        if torch.cuda.is_available() and torch.is_autocast_enabled("cuda"):
            if _get_cuda_autocast_dtype() != amp_dtype:
                cache = kwargs.get("cache")
                if cache is not None and getattr(cache, "dtype", None) != amp_dtype:
                    cache.keys = [k.to(amp_dtype) for k in cache.keys]
                    cache.values = [v.to(amp_dtype) for v in cache.values]
                    cache.dtype = amp_dtype
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    return orig_forward(*args, **kwargs)
        return orig_forward(*args, **kwargs)

    _forward_with_precision._robojepa_precision_dtype = amp_dtype  # type: ignore[attr-defined]
    wm.forward = _forward_with_precision
    return True


def install_layer_invariant_kv_patch(disable_specialize_int=True):
    """Eliminate O(L) Dynamo guard specialization across Transformer layers and context lengths.

    Upstream ``RoPEAttention.forward`` reads ``_t_off = cache.key_start[self.layer_id]`` right after
    ``KeyValueCache.update``'s graph break, causing Dynamo to guard ``self.layer_id == 0, 1, ..., L-1``
    and compile L separate Inductor graphs per context length (637s on 300M, >1000s on 1B/2B).
    Wrapping ``KeyValueCache.update`` with ``@torch.compiler.disable`` to populate a 0-D int64 tensor
    ``cache._t_off_buf`` and (for forward-only dynamic graphs) setting ``specialize_int = False``
    collapses compile time to O(1) (~73s cold, ~3s warm FX cache) with zero recompiles across
    ctx_len=1..18 and B>=2. For autodiff backward graphs (dynamic=False), keeping ``specialize_int``
    at default avoids a PyTorch 2.7 Inductor symbolic-shape ZeroDivisionError (``1 // s0``).
    """
    if disable_specialize_int and hasattr(torch._dynamo.config, "specialize_int"):
        torch._dynamo.config.specialize_int = False
    try:
        import inspect
        import textwrap
        from app.robo_jepa.robo_jepa.models.utils import modules as rj_mod
    except Exception:
        return False

    if getattr(rj_mod.KeyValueCache.update, "_robojepa_o1_kv_patched", False):
        return True

    orig_update = rj_mod.KeyValueCache.update

    @torch.compiler.disable
    def _patched_kv_update(self, new_k, new_v, layer=0, cache_size=None, update_cache=True):
        out_k, out_v = orig_update(
            self, new_k, new_v, layer=layer, cache_size=cache_size, update_cache=update_cache
        )
        val = int(self.key_start[layer])
        buf = getattr(self, "_t_off_buf", None)
        if buf is None or buf.device != out_k.device:
            buf = torch.tensor(val, dtype=torch.int64, device=out_k.device)
            self._t_off_buf = buf
        else:
            buf.fill_(val)
        return out_k, out_v

    _patched_kv_update._robojepa_o1_kv_patched = True  # type: ignore[attr-defined]
    rj_mod.KeyValueCache.update = _patched_kv_update

    old_line = "_t_off = cache.key_start[self.layer_id] if cache is not None else 0"
    new_line = "_t_off = getattr(cache, '_t_off_buf', cache.key_start[0]) if cache is not None else 0"
    try:
        src = textwrap.dedent(inspect.getsource(rj_mod.RoPEAttention.forward))
        if old_line in src:
            ns = dict(rj_mod.__dict__)
            exec(src.replace(old_line, new_line, 1), ns)
            rj_mod.RoPEAttention.forward = ns["forward"]
    except Exception as exc:
        print(f"[run_client] warning: RoPEAttention O(1) patch skipped: {exc!r}", file=sys.stderr)
        return False
    return True


def cast_large_predictor_weights(wm, amp_dtype, *, threshold_gb=10.0, force=None):
    """Cast Linear/Conv weights of large frozen predictors (>10 GB, e.g. 4B/8B) to ``amp_dtype``.

    Keeps RMSNorm/LayerNorm parameters in fp32 for numerical stability while halving static HBM
    footprint (4B: 15 GB -> 7.5 GB; 8B: 30 GB -> 15 GB) so 4B and 8B fit cleanly on A100-40GB.
    Controlled by ``PLAN_HALF_WEIGHTS`` ('auto' [default], '1', '0'). Never runs when PLAN_FP32=1.
    """
    if os.environ.get("PLAN_FP32", "0") == "1":
        return {"half_weights_cast": False, "half_weights_reason": "plan_fp32"}
    if amp_dtype not in (torch.float16, torch.bfloat16):
        return {"half_weights_cast": False, "half_weights_reason": "non_half_amp_dtype"}

    mode = (os.environ.get("PLAN_HALF_WEIGHTS", "auto") or "auto").strip().lower()
    if force is True:
        mode = "1"
    elif force is False:
        mode = "0"
    if mode in ("0", "false", "no", "off"):
        return {"half_weights_cast": False, "half_weights_reason": "disabled"}

    pred = getattr(wm, "transition_model", None) or getattr(wm, "model", None)
    if pred is None:
        return {"half_weights_cast": False, "half_weights_reason": "no_predictor"}

    total_bytes = sum(p.numel() * p.element_size() for p in pred.parameters())
    total_gb = total_bytes / 1e9
    if mode == "auto" and total_gb <= float(threshold_gb):
        return {
            "half_weights_cast": False,
            "half_weights_reason": f"below_threshold({total_gb:.2f}GB<={threshold_gb:.1f}GB)",
            "predictor_param_gb_before": round(total_gb, 3),
        }

    cast_modules = 0
    for mod in pred.modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
            mod.to(dtype=amp_dtype)
            cast_modules += 1
    after_gb = sum(p.numel() * p.element_size() for p in pred.parameters()) / 1e9
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "half_weights_cast": cast_modules > 0,
        "half_weights_dtype": str(amp_dtype).replace("torch.", ""),
        "half_weights_modules": cast_modules,
        "predictor_param_gb_before": round(total_gb, 3),
        "predictor_param_gb_after": round(after_gb, 3),
    }


def compile_predictor_on_wm(wm, mode="default", dynamic=True, backend=None, scope=None):
    """Compile the predictor module on a loaded WorldModel and bind both transition_model and model.

    ``scope="model"`` (default via ``PLAN_COMPILE_SCOPE``) compiles the whole predictor module using
    the O(1) layer-invariant KVCache patch (~73s cold compile at any depth, ~3s warm FX cache, zero
    recompiles across context lengths and batch sizes B>=2).
    """
    if type(wm).__name__ == "AOTWorldModelDispatcher":
        return {
            "compile_status": "skipped_aot",
            "compile_scope": "aot",
            "compiled_targets": [],
            "unwrapped_methods": [],
            "dynamo_cache_size_limit": int(getattr(torch._dynamo.config, "cache_size_limit", -1)),
        }

    pred = getattr(wm, "transition_model", None)
    if pred is None:
        pred = getattr(wm, "model", None)
    if pred is None:
        raise RuntimeError(f"WorldModel object of type {type(wm).__name__} has neither 'transition_model' nor 'model'")

    # Activation checkpointing is training-only; leaving it enabled at inference wraps every block in
    # torch.utils.checkpoint.checkpoint(), triggering a Dynamo SideEffects graph break on cache.update
    # and preventing Inductor fusion (matching upstream AOTWorldModelDispatcher.__init__).
    disabled_ckpt = False
    if getattr(pred, "use_activation_checkpointing", False):
        pred.use_activation_checkpointing = False
        disabled_ckpt = True

    kv_o1_patched = install_layer_invariant_kv_patch(disable_specialize_int=bool(dynamic))

    # Guard against policy_client.py's cache_size_limit=64 causing silent eager fallbacks across
    # distinct planner batch sizes / cache lengths.
    cur_limit = int(getattr(torch._dynamo.config, "cache_size_limit", 64))
    if cur_limit < 256:
        torch._dynamo.config.cache_size_limit = 256

    compile_kw = {"dynamic": dynamic}
    if backend is not None:
        compile_kw["backend"] = backend
    else:
        compile_kw["mode"] = mode

    req_scope = (scope if scope is not None else os.environ.get("PLAN_COMPILE_SCOPE", "model")).strip().lower()
    blocks = getattr(pred, "predictor_blocks", None)
    targets = []
    if req_scope == "blocks" and blocks is not None and len(blocks) > 0:
        resolved_scope = "blocks"
        for i in range(len(blocks)):
            blocks[i] = torch.compile(blocks[i], **compile_kw)
        targets.append(f"predictor_blocks[{len(blocks)}]")
    else:
        resolved_scope = "model"
        compiled = torch.compile(pred, **compile_kw)
        if hasattr(wm, "transition_model"):
            wm.transition_model = compiled
            targets.append("transition_model")
        if hasattr(wm, "model"):
            wm.model = compiled
            targets.append("model")

    unwrapped = unwrap_compiler_disable(wm)
    return {
        "compile_status": "ok",
        "compile_scope": resolved_scope,
        "compiled_targets": targets,
        "unwrapped_methods": unwrapped,
        "disabled_activation_checkpointing": disabled_ckpt,
        "layer_invariant_kv_patch": kv_o1_patched,
        "dynamo_cache_size_limit": int(getattr(torch._dynamo.config, "cache_size_limit", -1)),
    }


def _write_compile_meta(meta, plan_log=None):
    log_path = plan_log if plan_log is not None else os.environ.get("PLAN_LOG")
    if not log_path:
        return None
    if os.environ.get("RANK", "0") != "0":
        return None
    out_dir = os.path.dirname(os.path.abspath(log_path))
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "compile_meta.json")
    try:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    except OSError as exc:
        print(f"[run_client] warning: could not write {meta_path}: {exc!r}", file=sys.stderr)
        return None
    return meta_path


def maybe_compile_world_model(wm, *, plan_log=None, backend=None, capability=None):
    """Apply uniform torch.compile / PLAN_PRECISION according to env vars, log transparently, and write sidecar."""
    cuda_ok = torch.cuda.is_available()
    cap = capability if capability is not None else (torch.cuda.get_device_capability() if cuda_ok else None)
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    cfg = compile_config_from_env(capability=cap)
    deterministic = os.environ.get("DETERMINISTIC", "1") == "1"

    meta = {
        "plan_compile": cfg["enabled"],
        "compile_mode": cfg["mode"],
        "compile_dynamic": cfg["dynamic"],
        "precision_requested": cfg["precision_requested"],
        "precision_resolved": cfg["precision_resolved"],
        "plan_fp32": os.environ.get("PLAN_FP32"),
        "planner": os.environ.get("PLANNER", "cem"),
        "cem_roofline": os.environ.get("PLAN_CEM_ROOFLINE", "0") == "1",
        "deterministic": deterministic,
        "gpu_name": gpu_name,
        "gpu_capability": list(cap) if cap is not None else None,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "turing_gqa_patch": bool(getattr(_F.scaled_dot_product_attention, "_gqa_turing_patched", False)),
        "precision_override_installed": False,
        "compiled_targets": [],
        "unwrapped_methods": [],
        "dynamo_cache_size_limit": int(getattr(torch._dynamo.config, "cache_size_limit", -1)),
        "compile_status": "disabled",
        "compile_error": None,
        "notes": [],
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    if not cfg["enabled"] and not cfg["precision_explicit"]:
        return wm, meta

    if cfg["precision_resolved"] == "bf16" and cap is not None and cap[0] < 8:
        msg = f"PLAN_PRECISION=bf16 requested on pre-Ampere GPU sm_{cap[0]}{cap[1]}; bf16 lacks native tensor cores"
        meta["notes"].append(msg)
        print(f"[run_client] warning: {msg}", file=sys.stderr)

    hw_info = cast_large_predictor_weights(wm, cfg["amp_dtype"])
    meta.update(hw_info)

    if cfg["enabled"]:
        if cfg.get("auto_static_autodiff"):
            meta["notes"].append(
                f"Auto-selected dynamic=False for autodiff planner '{meta['planner']}' to avoid PyTorch 2.7 "
                "AOTAutograd backward symbolic-shape ZeroDivisionError (1 // s0)"
            )
        if deterministic:
            meta["notes"].append(
                "DETERMINISTIC=1 active (warn_only=True); if Inductor raises at first forward, re-run with DETERMINISTIC=0"
            )
        if cfg["mode"] == "reduce-overhead":
            meta["notes"].append(
                "PLAN_COMPILE_MODE=reduce-overhead enables CUDA graphs, which may conflict with dynamic shapes or KV-cache mutations"
            )
        try:
            res = compile_predictor_on_wm(
                wm,
                mode=cfg["mode"],
                dynamic=cfg["dynamic"],
                backend=backend,
            )
            meta.update(res)
        except Exception as exc:
            meta["compile_status"] = "error"
            meta["compile_error"] = repr(exc)
            _write_compile_meta(meta, plan_log=plan_log)
            print(
                f"[run_client] ERROR: torch.compile failed (mode={cfg['mode']} dynamic={cfg['dynamic']} "
                f"deterministic={deterministic} gpu={gpu_name} torch={torch.__version__}): {exc!r}",
                file=sys.stderr,
            )
            raise

    # Install autocast dtype override if bf16 is active (policy_client.py hardcodes fp16 autocast).
    if cfg["amp_dtype"] != torch.float16:
        meta["precision_override_installed"] = install_precision_override(wm, cfg["amp_dtype"])

    cap_str = f"sm_{cap[0]}{cap[1]}" if cap is not None else "cpu"
    print(
        f"[run_client] predictor runtime: compile={cfg['enabled']} status={meta['compile_status']} "
        f"mode={cfg['mode']} dynamic={cfg['dynamic']} precision={cfg['precision_resolved']} "
        f"(req={cfg['precision_requested']}, plan_fp32={meta['plan_fp32']}) "
        f"gpu={gpu_name} ({cap_str}) torch={torch.__version__} deterministic={deterministic} "
        f"targets={meta['compiled_targets']} unwrapped={meta['unwrapped_methods']}",
        file=sys.stderr,
    )
    meta_path = _write_compile_meta(meta, plan_log=plan_log)
    if meta_path:
        print(f"[run_client] wrote compile metadata -> {meta_path}", file=sys.stderr)

    return wm, meta


def patch_world_model_load_pretrained(wm_cls, *, plan_log=None, backend=None):
    """Dynamically wrap WorldModel.load_pretrained so every loaded WorldModel goes through maybe_compile_world_model."""
    cur_func = getattr(wm_cls.load_pretrained, "__func__", wm_cls.load_pretrained)
    if getattr(cur_func, "_robojepa_compile_patched", False):
        return
    orig_func = cur_func

    def _wrapped_load_pretrained(cls, *args, **kwargs):
        # Load large 4B/8B checkpoints on CPU first so fp16 Linear weight casting happens BEFORE GPU allocation
        orig_device = kwargs.get("device")
        plan_fp32 = os.environ.get("PLAN_FP32", "0") == "1"
        hw_mode = (os.environ.get("PLAN_HALF_WEIGHTS", "auto") or "auto").strip().lower()
        staged_cpu = False
        if not plan_fp32 and hw_mode not in ("0", "false", "no", "off"):
            ckpt_arg = args[0] if args else kwargs.get("checkpoint_path", "")
            wfile = kwargs.get("weights_filename") or "world_model.pth.tar"
            try:
                cand = os.path.join(str(ckpt_arg), str(wfile))
                if os.path.exists(cand) and os.path.getsize(os.path.realpath(cand)) > 10_000_000_000:
                    if orig_device is not None and str(orig_device).startswith("cuda"):
                        kwargs["device"] = "cpu"
                        staged_cpu = True
            except OSError:
                pass
        wm = orig_func(cls, *args, **kwargs)
        wm, _ = maybe_compile_world_model(wm, plan_log=plan_log, backend=backend)
        if staged_cpu and orig_device is not None:
            wm.to(orig_device)
        return wm

    _wrapped_load_pretrained._robojepa_compile_patched = True  # type: ignore[attr-defined]
    wm_cls.load_pretrained = classmethod(_wrapped_load_pretrained)


# ── Offline torch.hub & font fallbacks + policy_client launcher ─────────────────────────────────────────


def _install_offline_hub_patch():
    """Resolve unpinned GitHub repos in torch.hub to 'main' locally without network calls."""
    import torch.hub as _hub

    if getattr(_hub._parse_repo_info, "_robojepa_offline_patched", False):
        return
    _parse_repo_info = _hub._parse_repo_info

    def _offline_repo_info(github):
        if ":" in github:
            return _parse_repo_info(github)
        owner, name = github.split("/")
        return owner, name, "main"

    _offline_repo_info._robojepa_offline_patched = True  # type: ignore[attr-defined]
    _hub._parse_repo_info = _offline_repo_info


def _install_font_fallback():
    """Fallback to matplotlib's bundled DejaVu fonts if /usr/share/fonts/dejavu/DejaVuSans.ttf is missing."""
    from PIL import ImageFont

    if getattr(ImageFont.truetype, "_robojepa_font_patched", False):
        return
    _truetype = ImageFont.truetype

    def _truetype_fallback(font=None, *args, **kwargs):
        if isinstance(font, str) and not os.path.exists(font):
            import matplotlib

            local = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", os.path.basename(font))
            if os.path.exists(local):
                font = local
        return _truetype(font, *args, **kwargs)

    _truetype_fallback._robojepa_font_patched = True  # type: ignore[attr-defined]
    ImageFont.truetype = _truetype_fallback


def main():
    if DETERMINISTIC:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)  # an op without a deterministic kernel warns

    if torch.cuda.is_available():
        install_turing_gqa_patch()

    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.environ["REPO"]
    client_dir = os.path.join(repo, "scripts", "deployment", "agents", "world_model")
    sys.path[:0] = [here, repo, os.path.join(repo, "scripts", "deployment"), client_dir]

    from app.robo_jepa.mpc import mpc_utils
    from app.robo_jepa.world_model import WorldModel

    import planners

    mpc_utils.cem = planners.make_planner(os.environ.get("PLANNER", "cem"))
    patch_world_model_load_pretrained(WorldModel)
    _install_offline_hub_patch()
    _install_font_fallback()

    script = os.path.join(client_dir, "policy_client.py")
    sys.argv = [script] + sys.argv[1:]
    os.chdir(client_dir)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
