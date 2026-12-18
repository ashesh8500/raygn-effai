"""Planners that stand in for mpc_utils.cem inside the official policy_client.py: same arguments, same return value
(rewards, means, stds). run_client.py swaps the one named by PLANNER in (make_planner); the official code stays
untouched.

Planners (PLANNER=<name>, see PLANNERS), one file per family:
    cem         the official CEM, the baseline (mpc_utils.cem, unchanged)
    mppi        MPPI: samples around the current plan, weighted by exp(-J / temperature)       sampling.py
    cmaes       CMA-ES                                                                           sampling.py
    gn          Gauss-Newton on the l2 residual; with GN_SIGMA > 0 its Jacobian comes from
                Gaussian smoothing ("smoothed GN")                                               gauss_newton.py
    gd          gradient descent on the central-difference gradient of J; with GD_SIGMA > 0 on
                the sampled gradient of the Gaussian-smoothed J                                  gauss_newton.py
    adam        gradient-based shooting: Adam on the plan, by backpropagation through the
                predictor                                                                        shooting.py
    lbfgs       the same with L-BFGS                                                             shooting.py
    gn_fd       finite-difference damped Gauss-Newton with a batched sweep of step lengths
                along the step ("Ray-GN")                                                        ray_gn.py
    cem_gn, cem_lbfgs
                a sampled proposal, then refined by gn_fd or L-BFGS                              ray_gn.py
    cem_box     CEM inside the action domain                                                     ray_gn.py
    h_gn        coarse-to-fine switch between a sampled proposal and Gauss-Newton                ray_gn.py

Every planner but cem is a function plan(problem, x0) -> (x, sims) (core.py says what each is), and they share one
entry, solve(): it builds the problem of the call with its action domain, takes the client's previous plan as x0,
runs the planner in the precision PLAN_FP32 sets, and packs the plan x into cem()'s return value. To add a planner,
write such a function and add it to PLANNERS.

Environment variables shared by all planners but cem:
    PLANNER           the entry of PLANNERS to use (default cem; read by run_client.py)
    PLAN_BOX          b > 0: the planners search each coordinate of a step in [-b, b] metres. 0: the ball of radius
                      PLAN_BALL_R (default the client's maxnorm). Unset: the box the model sees, 0.05 *
                      action_repeat, on the clipped embodiment (EMBODIMENT=2: Reach, ObjectReach); the ball on the
                      unclipped one (EMBODIMENT=3: ObstacleReach, ObjectPush). See core.action_domain
    PLAN_FP32         1 (default): the rollouts run in fp32, the fp16 KV cache cast up; 0: under the client's fp16
                      autocast, as cem()
    PLAN_CHUNK        batch size of the rollouts (default 32)
    PLAN_FACE_EXTEND  > 0: on a box, coordinates of the returned plan within 2 mm of +-b are moved to +-PLAN_FACE_EXTEND
                      (default 0, off)
    PLAN_LOG          one JSON line per planning call (set by run_task.sh)
    PLAN_SEED_OFFSET  k (default 0): a different random draw on the same setup
    PLAN_PATCH_POW    q > 0: patch weighting, for cem too. The cost weights each patch by how much it must change
                      from the episode's first observation to the goal, to the power q (core.patch_weights; the
                      presets use 4). 0 (default): off. Not for the ray_gn.py planners, which build their own cost
    EMBODIMENT        embodiment id (exported by run_task.sh)
Per planner:
    MPPI_SAMPLES, MPPI_ITERS, MPPI_SIGMA, MPPI_DECAY, MPPI_TEMP           mppi
    CMA_SAMPLES, CMA_ITERS, CMA_SIGMA                                    cmaes
    GN_ITERS, GN_EPS, GN_LOSS (l2 | irls), GN_STARTS                     gn
    GN_SIGMA, GN_SAMPLES, GN_SIGMA_DECAY                                 gn: Jacobian from Gaussian smoothing (off at 0)
    GN_STEP           clip (default): the unconstrained step, then projected; qp: the step minimized over the box
    GD_LR, GD_ITERS, GD_EPS                                              gd
    GD_SIGMA, GD_SAMPLES, GD_SIGMA_DECAY                                 gd: gradient from Gaussian smoothing (off at 0)
    PLAN_K            candidate plans optimized in parallel (default 8 adam/lbfgs, 4 cem_lbfgs)
    PLAN_ITERS        Adam steps (default 20) or L-BFGS iterations (default 10)
    PLAN_LR           step size (default 0.1 Adam, 1.0 L-BFGS)
    PLAN_INIT_STD     std of the perturbations (default min(robot_init_std, 0.7 * b) on a box, else robot_init_std)
    PLAN_GRAD_CHUNK   candidates per forward+backward pass (default 4; lower it on out-of-memory)
    PLAN_LOSS_SCALE   J is multiplied by this before the backward pass (default 4096), so that small fp16 gradients
                      don't underflow; non-finite gradients are zeroed and counted (nonfinite in PLAN_LOG)
    PLAN_LOSS         the cost descended: l2 (default adam/lbfgs/cem_lbfgs) or l1 (default gn_fd/cem_gn, IRLS).
                      Either way all planners pick and report candidates by J (l1), so they stay comparable
    gn_fd, cem_gn, cem_lbfgs, cem_box, h_gn: PLAN_FD_*, PLAN_GN_*, PLAN_PROPOSAL_*, PLAN_TOP_M, PLAN_MAX_ROLLOUTS, ...,
                      see the top of ray_gn.py

Every planning call of a known setup seed first seeds Python's, numpy's and torch's generators from (seed, step,
PLAN_SEED_OFFSET) (make_planner), so the random samples depend on the call alone, not on what the process ran
before.
"""

import json
import os
import random
import time

import numpy as np
import torch

if __package__:
    from . import classical_gn, core, gauss_newton, grid_oracle, ray_gn, sampling, shooting
else:
    import classical_gn
    import core
    import gauss_newton
    import grid_oracle
    import ray_gn
    import sampling
    import shooting

try:
    from app.robo_jepa.mpc import mpc_utils

    _cem = mpc_utils.cem  # the original, taken before run_client.py swaps the module attribute
except ImportError:  # allows standalone CPU unit testing without a robo_jepa checkout
    mpc_utils = None
    _cem = None

PLANNERS = {
    "mppi": sampling.plan_mppi,
    "cmaes": sampling.plan_cmaes,
    "gn": gauss_newton.plan_gn,
    "gd": gauss_newton.plan_gd,
    "adam": shooting.plan_adam,
    "lbfgs": shooting.plan_lbfgs,
    "gn_fd": ray_gn.plan_gn_fd,
    "cem_gn": ray_gn.plan_cem_gn,
    "cem_lbfgs": ray_gn.plan_cem_lbfgs,
    "cem_box": ray_gn.plan_cem_box,
    "h_gn": ray_gn.plan_h_gn,
    "gn_ls_backtrack": classical_gn.plan_gn_ls_backtrack,
    "gn_ls_seq": classical_gn.plan_gn_ls_seq,
    "gn_tr": classical_gn.plan_gn_tr,
    "grid_oracle": grid_oracle.plan_grid_oracle,
}


def solve(name, world_model, wm_state, goal_features, patch_w=None, **kw):
    """One planning call of PLANNERS[name], with cem()'s arguments and return value (rewards, means, stds): one entry
    of each, the plan's per-view similarity, the plan [R, 7] and zeros. sims is computed here by one rollout of the
    plan (not counted) if the planner did not return it. patch_w: the episode's patch weights (None: off)."""
    core.check_call(goal_features, kw)
    problem = core.make_problem(world_model, wm_state, goal_features, kw, patch_w)
    x0 = core.previous_plan(kw.get("prev_actions"), problem.R, problem.device)
    with core.fp32():
        x, sims = PLANNERS[name](problem, x0)
        if sims is None:
            sims = problem.score.per_view_sims(problem.features(x[None], count=False))[0]
    x, meta = core.apply_face_extend(x, problem.domain)  # also moves x to the CPU
    core.EXTRA.update(meta)
    plan = core.to_actions(x[None])[0]
    return [sims.cpu()], [plan], [torch.zeros_like(plan)]


def _default_l1_objective(goal, state):
    return -torch.abs(goal - state).mean(-1)


def cem_roofline(
    world_model,
    wm_state,
    goal_features,
    rollout=1,
    cem_steps=15,
    action_dim=7,
    action_repeat=1,
    momentum_mean=0.0,
    momentum_std=0.25,
    momentum_mean_gripper=0.0,
    momentum_std_gripper=0.25,
    actions_suffix=None,
    samples=100,
    cutoff=0.95,
    verbose=False,
    use_gripper=False,
    maxnorm=0.05,
    view_weights=None,
    robot_init_std=0.05,
    gripper_init_std=0.10,
    maxgripper=0.10,
    objective=None,
    translation_only=True,
    num_batches=1,
    prev_actions=None,
    prev_stds=None,
    world_size=1,
    rank=0,
    step_func=None,
    device="cuda",
    use_cache=True,
    global_step=0,
    total_steps=100,
):
    """Bit-exact mathematical replica of upstream ``mpc_utils.cem`` without its three systems stalls:
    1. Transfers the B=1 context ``wm_state`` to ``device`` once and repeats the KV cache in GPU HBM
       per batch instead of repeating on CPU and copying N× over PCIe on every ``batch_no``.
    2. Drops per-batch ``gc.collect()`` inside the inner loop (keeping ``del history``).
    3. Passes ``batch=max(samples, 100)`` to ``step_func`` instead of hardcoded ``batch=100``.
    """
    if objective is None:
        objective = mpc_utils.l1 if (mpc_utils is not None and hasattr(mpc_utils, "l1")) else _default_l1_objective
    if step_func is None:
        step_func = world_model.step
    rollout = min(rollout, total_steps - global_step)
    if prev_actions is None:
        mean = torch.zeros((rollout, action_dim))
    else:
        mean = prev_actions
        if len(prev_actions) < rollout:
            new_actions = torch.zeros((rollout - len(prev_actions), action_dim))
            mean = torch.cat([mean, new_actions])
    std = torch.cat(
        [
            torch.ones((rollout, action_dim - 1)) * robot_init_std,
            torch.ones((rollout, 1)) * gripper_init_std,
        ],
        dim=1,
    )
    if translation_only:
        std[:, 3:6] = 0.0

    # Transfer B=1 context once to GPU; each batch repeats inside HBM instead of PCIe copy + gc.collect().
    wm_state_gpu = wm_state.to(device)
    _, _, V, H, W, C = wm_state_gpu.features.shape
    batch_arg = max(int(samples), 100)
    mean_list = []
    std_list = []
    rewards = []
    for _step in range(cem_steps):
        action_batches = []
        reward_batches = []
        for _batch_no in range(num_batches):
            action_stats = []
            rewards_sequence = torch.zeros((samples, rollout, V))
            history = wm_state_gpu.repeat(samples)
            for h in range(rollout):
                r = np.random.uniform(size=samples)
                th1 = np.random.uniform(size=samples) * 2 * np.pi
                th2 = np.random.uniform(size=samples) * 2 * np.pi
                x = r * np.cos(th1) * np.cos(th2)
                y = r * np.cos(th1) * np.sin(th2)
                z = r * np.sin(th1)
                action_samples = np.stack([x, y, z], axis=1)
                rotation_samples = np.random.normal(size=(samples, 3))
                action_samples = torch.from_numpy(action_samples).float()
                rotation_samples = torch.from_numpy(rotation_samples).float()
                action_samples = torch.cat([action_samples, rotation_samples], dim=1)
                action_samples = action_samples * std[h][:6] + mean[h][:6]
                if translation_only:
                    action_samples[:, 3:6] = 0.0
                action_norms = action_samples[:, :3].norm(p=2, dim=1, keepdim=True)
                action_samples[:, :3] = torch.where(
                    action_norms < maxnorm,
                    action_samples[:, :3],
                    action_samples[:, :3] / action_norms * maxnorm,
                )
                if use_gripper:
                    gripper_actions = torch.randn((samples, 1)) * std[h][6:] + mean[h][6:]
                    gripper_actions.clip_(min=-maxgripper, max=maxgripper)
                else:
                    gripper_actions = torch.zeros((samples, 1))
                action_samples = torch.cat([action_samples, gripper_actions], dim=1)
                new_action = action_samples[:, None]
                action_stats.append(new_action.cpu())
                for _k in range(action_repeat):
                    state, history = step_func(
                        new_action / action_repeat,
                        history,
                        no_grad=True,
                        device=device,
                        use_cache=use_cache,
                        batch=batch_arg,
                    )
                if isinstance(goal_features, dict):
                    if (h + global_step + 1) in goal_features:
                        sims = objective(
                            goal_features[h + global_step + 1].reshape(1, -1),
                            state.reshape(samples, -1).to(device),
                        ).cpu()
                        rewards_sequence[:, h] = sims
            del history
            action_stats = torch.cat(action_stats, dim=1)
            action_batches.append(action_stats.cpu())
            reward_batches.append(rewards_sequence)
            if not isinstance(goal_features, dict):
                sims = objective(goal_features.flatten(3, 5), state.flatten(3, 5).to(device))
                rewards_sequence[:, h : h + 1] = sims.cpu()
        reward_batches = torch.cat(reward_batches, dim=0).to(device)
        action_stats = torch.cat(action_batches, dim=0).to(device)
        if world_size != 1:
            import torch.distributed as dist

            dist.barrier()
            reward_placeholders = [torch.zeros_like(reward_batches) for _ in range(world_size)]
            dist.all_gather(reward_placeholders, reward_batches)
            reward_batches = torch.cat(reward_placeholders)
            dist.barrier()
            action_stats0 = action_stats.to(device)
            action_placeholders = [torch.zeros_like(action_stats0) for _ in range(world_size)]
            dist.all_gather(action_placeholders, action_stats0)
            action_stats = torch.cat(action_placeholders).cpu()
            dist.barrier()
        else:
            reward_batches = reward_batches.cpu()
            action_stats = action_stats.cpu()
        returns = reward_batches.sum(1)
        sims = returns.clone()
        if cutoff > 1:
            cutoff_n = int(cutoff)
        else:
            cutoff_n = max(int(num_batches * samples * world_size * (1 - cutoff)), 3)
        vw = [1.0 / returns.shape[1] for _ in range(returns.shape[1])] if view_weights is None else view_weights
        for j, w in enumerate(vw):
            returns[:, j] *= w
        top_sims = returns.sum(1).cpu().topk(cutoff_n, largest=True)
        indices = top_sims.indices
        selected_actions = action_stats[indices]
        new_mean = selected_actions.mean(0)
        new_std = selected_actions.std(0)
        reward_mask = (reward_batches.sum(2) != 0).any(0).flip(0).long().cumsum(0).flip(0).bool()
        mean_update_robot = new_mean[:, :6] * (1 - momentum_mean) + mean[:, :6] * momentum_mean
        std_update_robot = new_std[:, :6] * (1 - momentum_std) + std[:, :6] * momentum_std
        mean_update_gripper = new_mean[:, 6:] * (1 - momentum_mean_gripper) + mean[:, 6:] * momentum_mean_gripper
        std_update_gripper = new_std[:, 6:] * (1 - momentum_std_gripper) + std[:, 6:] * momentum_std_gripper
        mean_update = torch.cat([mean_update_robot, mean_update_gripper], dim=1)
        std_update = torch.cat([std_update_robot, std_update_gripper], dim=1)
        mean = torch.where(reward_mask.unsqueeze(1).cpu(), mean_update, mean)
        std = torch.where(reward_mask.unsqueeze(1).cpu(), std_update, std)
        mean_list.append(mean.clone())
        std_list.append(std.clone())
        rewards.append(sims[top_sims.indices].mean(0))
        if verbose and rank == 0:
            print(
                f"[cem_roofline] gs={global_step} iter={_step + 1}/{cem_steps} "
                f"top_sim={top_sims.values.mean().item():.4f} samples={samples}x{num_batches}",
                flush=True,
            )
    del wm_state_gpu
    return rewards, mean_list, std_list


# ── the wrapper run_client.py installs as mpc_utils.cem ───────────────────────────────────────────────


def make_planner(name):
    """The planner `name` with cem()'s signature (cem itself, or solve), with one JSON line per planning call appended
    to PLAN_LOG: setup seed, step, the call's random seed, wall-clock time, predictor rollouts (forward; backwards: how
    many of them were also differentiated), the GPU memory allocated when the call starts and its peak during the
    call (PyTorch tensors only, torch.cuda.max_memory_allocated; the difference is what the planner itself needs),
    J of the executed plan (J_exec), the model's J after each of its steps (J_steps), the executed action, J after
    each iteration (trace: (rollouts so far, J), from TRACE; for CEM the mean J of the elites per iteration), and for
    CEM that mean in its last iteration (J_elite). Planners that fill EXTRA add its entries, which replace that trace
    where they hold one: adam / lbfgs log J of the warm start (J_warm), the best J they found (J_best), evaluations
    of all K candidates (evals), candidates with non-finite gradients (nonfinite) and after every evaluation (trace:
    (rollouts so far, best J so far, seconds so far)); the ray_gn.py planners log theirs (see there). t_start is the
    call's start (Unix time, s): the gaps between calls are the time spent outside planning (env steps, encoding).

    The client runs its task files in sorted(os.listdir()) order (policy_client.py), not in the order the seeds
    were listed: ts10.json before ts3.json. TASK_DIR (run_task.sh) recovers each call's seed from that order."""
    if name != "cem" and name not in PLANNERS:
        raise KeyError(f"PLANNER={name}: one of cem, {', '.join(PLANNERS)}")
    calls, episode = [0], [-1]
    patch_w = [None]  # PLAN_PATCH_POW > 0: the current episode's patch weights [V, P], from its first call
    task_dir = os.environ.get("TASK_DIR")
    seeds = [int(f[2:-5]) for f in sorted(os.listdir(task_dir)) if f.endswith(".json")] if task_dir else None

    def planner(world_model, wm_state, goal_features, **kw):
        step = kw.get("global_step", 0)  # 0 at the first call of every episode
        episode[0] += step == 0
        seed = seeds[episode[0]] if seeds and episode[0] < len(seeds) else None  # bookkeeping must never raise
        q = core.env("PLAN_PATCH_POW", 0.0)
        if q > 0 and (step == 0 or patch_w[0] is None):
            patch_w[0] = core.patch_weights(wm_state, goal_features, q)  # kept for the whole episode
            log = os.environ.get("PLAN_LOG")
            if log:  # one [V, P] array per setup, for inspection
                try:
                    np.save(os.path.join(os.path.dirname(log), f"patch_w_seed{seed}.npy"), patch_w[0].cpu().numpy())
                except OSError as e:
                    print(f"[planners] could not save the patch weights: {e!r}")
        if patch_w[0] is not None and name == "cem":
            kw = dict(kw, objective=core.patch_l1(patch_w[0], goal_features))
        rng_seed = None if seed is None else 1000 * seed + step + 1_000_000 * core.env("PLAN_SEED_OFFSET", 0)
        if rng_seed is not None:  # cem() samples from the global generators (np.random, torch.randn)
            random.seed(rng_seed)
            np.random.seed(rng_seed)
            torch.manual_seed(rng_seed)  # CUDA generators too
        core.ROLLOUTS, core.BACKWARDS, core.TRACE[:] = 0, 0, []
        core.EXTRA.clear()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            mem_start = torch.cuda.memory_allocated()
        else:
            mem_start = 0
        t = time.time()
        use_cem_roofline = name == "cem" and core.env("PLAN_CEM_ROOFLINE", 0) == 1
        if name == "cem":
            cem_fn = cem_roofline if use_cem_roofline else _cem
            rewards, means, stds = cem_fn(world_model, wm_state, goal_features, **kw)
        else:
            rewards, means, stds = solve(name, world_model, wm_state, goal_features, patch_w=patch_w[0], **kw)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_peak = torch.cuda.max_memory_allocated()
        else:
            mem_peak = 0
        seconds = time.time() - t
        if name == "cem":
            rollouts = kw["cem_steps"] * kw["samples"] * kw.get("num_batches", 1) * kw.get("world_size", 1)
        else:
            rollouts = core.ROLLOUTS
        problem = core.make_problem(world_model, wm_state, goal_features, kw, patch_w[0])
        x = means[-1][: problem.R, :3].to(problem.device)
        # J after each step of the executed plan, from one rollout (not counted); J_exec is the last one
        Fs = problem.features(x[None], count=False, every=True)  # [1, V, R*D]
        D = problem.score.goal.shape[-1]
        J_steps = [problem.score.J(Fs[..., h * D : (h + 1) * D]).item() for h in range(Fs.shape[-1] // D)]
        rec = dict(planner=name, call=calls[0], seed=seed, rng_seed=rng_seed, global_step=step,
                   t_start=round(t, 3), seconds=round(seconds, 3), rollouts=rollouts, backwards=core.BACKWARDS,
                   gpu_mem_start_gb=round(mem_start / 1e9, 3), gpu_mem_peak_gb=round(mem_peak / 1e9, 3),
                   J_exec=J_steps[-1], J_steps=J_steps, action=x.flatten().tolist(), trace=list(core.TRACE))
        rec.update(core.EXTRA)  # adam, lbfgs and the ray_gn.py planners keep their own trace there
        if name == "cem":
            # cem() returns, per iteration, the per-view reward averaged over its elites (higher is better): the trace
            # the other planners log, (rollouts so far, J)
            w = problem.score.w.cpu()
            rec["J_elite"] = -(rewards[-1].float() * w).sum().item()
            rec["cem_roofline"] = bool(use_cem_roofline)
            per_iter = kw["samples"] * kw.get("num_batches", 1) * kw.get("world_size", 1)
            rec["trace"] = [(per_iter * (i + 1), -(r.float().cpu() * w).sum().item()) for i, r in enumerate(rewards)]
        log = os.environ.get("PLAN_LOG")
        if log:
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        calls[0] += 1
        return rewards, means, stds

    return planner
