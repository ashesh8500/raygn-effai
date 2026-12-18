"""Gauss-Newton (gn) and gradient descent (gd) on derivatives estimated from rollouts: central differences, or the
derivative of the Gaussian-smoothed cost from samples. Each is plan(problem, x0) -> (x, sims), see core.py."""

import itertools

import torch

if __package__:
    from . import core
else:
    import core


# ── Gauss-Newton ───────────────────────────────────────────────────────────────────────────────────────


def box_qp(H, g, lo, hi):
    """min 1/2 d'Hd + g'd subject to lo <= d <= hi, H positive definite. For a few coordinates every active set is
    tried (each coordinate free, at lo or at hi; 27 for one Reach step) and the best feasible solution kept: the
    KKT point is one of them. Projecting the unconstrained step instead can turn it away from descent."""
    dev = g.device
    H, g, lo, hi = H.double().cpu(), g.double().cpu(), lo.double().cpu(), hi.double().cpu()
    n = len(g)
    if n > 6:
        return torch.linalg.solve(H, -g).clamp(lo, hi).float().to(dev)
    best, best_q = torch.zeros(n, dtype=torch.float64), 0.0  # d = 0 is feasible: x is inside the box
    for pattern in itertools.product((0, 1, 2), repeat=n):
        p = torch.tensor(pattern)
        free = p == 0
        d = torch.where(p == 1, lo, hi)
        if free.any():
            d[free] = torch.linalg.solve(H[free][:, free], -(g[free] + H[free][:, ~free] @ d[~free]))
        if (d < lo - 1e-12).any() or (d > hi + 1e-12).any():
            continue
        q = (0.5 * d @ H @ d + g @ d).item()
        if q < best_q:
            best, best_q = d, q
    return best.float().to(dev)


def smoothed_jacobian(problem, x, r, sigma, samples):
    """dr/dx of the Gaussian-smoothed residual, [n, m]: the least-squares linear fit of r over x + sigma eps_i,
    eps_i ~ N(0, I), i = 1..samples.
    The points are not projected: beyond the box the model sees them clipped, and that flat region is part of what
    the smoothing averages over."""
    n = x.numel()
    D = torch.randn(samples, n, device=x.device) * sigma
    F = problem.features((x.flatten()[None] + D).view(samples, *x.shape))
    dR = problem.score.residual(F) - r[None]  # [samples, m]
    with torch.autocast("cuda", enabled=False):
        return torch.linalg.pinv(D.double()).float() @ dR.float()  # [n, samples] @ [samples, m]


def gn_solve(problem, x, iters, eps, loss="l2"):
    """Gauss-Newton from x. Each iteration: a central-difference Jacobian (2n rollouts), then five step sizes (the
    damping values `lams`) tried in one batch (5 rollouts); keep the best if it lowers the cost, else stop.

    loss="l2" minimizes ||r||^2 (Gauss-Newton proper); loss="irls" reweights by 1/|r| each iteration, i.e.
    Gauss-Newton on the l1 objective J itself (iteratively reweighted least squares).
    GN_SIGMA > 0: the Jacobian of the Gaussian-smoothed residual instead (smoothed_jacobian, GN_SAMPLES rollouts),
    sigma multiplied by GN_SIGMA_DECAY after every iteration; an iteration whose best step does not lower the cost
    keeps x and goes on at the smaller sigma (down to 1e-3) instead of stopping."""
    score = problem.score
    F = problem.features(x[None])
    r = score.residual(F)[0]
    best_J = score.J(F)[0].item()
    core.TRACE.append((core.ROLLOUTS, best_J))
    lams = torch.tensor([1e-6, 1e-3, 1e-2, 1e-1, 1.0], device=x.device)  # > 0: a coordinate can be flat
    sigma, samples, decay = core.env("GN_SIGMA", 0.0), core.env("GN_SAMPLES", 32), core.env("GN_SIGMA_DECAY", 0.7)
    for _ in range(iters):
        if sigma > 0:
            Jac = smoothed_jacobian(problem, x, r, sigma, samples)
            sigma *= decay
        else:
            Fp, Fm = core.finite_difference_features(problem, x, eps)
            Jac = (score.residual(Fp) - score.residual(Fm)) / (2 * eps)  # [n, m], row j = dr/dx_j
        with torch.autocast("cuda", enabled=False):  # sums over 10^6 residuals: never in fp16
            Jac, r32 = Jac.float(), r.float()
            if loss == "irls":
                c = score.s.expand_as(F).flatten() / r32.abs().clamp_min(1e-6)  # J = sum s_i |r_i| ~ sum c_i r_i^2 / 2
                A, g = (Jac * c) @ Jac.T, Jac @ (c * r32)
            else:
                A, g = Jac @ Jac.T, Jac @ r32
            mu = A.diagonal().mean().clamp_min(1e-12)
            n = A.shape[0]
            I = torch.eye(n, device=x.device)
            if core.env("GN_STEP", "clip") == "qp":  # the damped model minimized over the box itself
                lo, hi = -problem.box - x.flatten(), problem.box - x.flatten()
                steps = torch.stack([box_qp(A + lam * mu * I, g, lo, hi) for lam in lams])
            else:  # the unconstrained step, projected onto the box below
                steps = torch.stack([torch.linalg.solve(A + lam * mu * I, -g) for lam in lams])
        cand = core.project(x[None] + steps.view(-1, *x.shape), problem.box, problem.maxnorm)
        Fc = problem.features(cand)
        cost = score.J(Fc) if loss == "irls" else (score.residual(Fc) ** 2).sum(-1)
        now = score.J(F)[0] if loss == "irls" else (r**2).sum()
        k = int(cost.argmin())
        if cost[k] >= now:
            if sigma >= 1e-3:  # smoothed: a step of the coarse model may miss; stay, retry at the smaller sigma
                continue
            break
        x, F = cand[k], Fc[k : k + 1]
        r = score.residual(F)[0]
        best_J = score.J(F)[0].item()
        core.TRACE.append((core.ROLLOUTS, best_J))
    return x, F


def plan_gn(problem, x0):
    """gn_solve from the previous plan (GN_ITERS, GN_EPS, GN_LOSS), and from GN_STARTS more starts: random
    directions at half the norm bound. Returns the best."""
    x0 = x0.clamp(-problem.box, problem.box)
    starts = [x0]
    n_extra = core.env("GN_STARTS", 0)
    if n_extra:
        d = torch.randn(n_extra, *x0.shape, device=x0.device)
        starts += list(core.project(d / d.norm(dim=-1, keepdim=True) * problem.maxnorm / 2, problem.box,
                                    problem.maxnorm))
    best = None
    for x in starts:
        x, F = gn_solve(problem, x, core.env("GN_ITERS", 10), core.env("GN_EPS", 0.01), core.env("GN_LOSS", "l2"))
        J = problem.score.J(F)[0].item()
        if best is None or J < best[0]:
            best = (J, x, F)
    return best[1], problem.score.per_view_sims(best[2])[0]


# ── gradient descent on a finite-difference or smoothed gradient ───────────────────────────────────────


def gd_gradient(problem, x, eps, sigma=0.0, samples=32):
    """(J(x), g) for plan_gd, g shaped as x. sigma = 0: J at x from one rollout, g by central differences at eps.
    sigma > 0: the sampled gradient of the Gaussian-smoothed J, 1/(M sigma) sum_i (J(x + sigma eps_i) - J(x)) eps_i
    with eps_i ~ N(0, I), i = 1..M = samples, J at x and at the M points in one batch."""
    score = problem.score
    if sigma > 0:
        E = torch.randn(samples, *x.shape, device=x.device)
        Js = score.J(problem.features(torch.cat([x[None], x[None] + sigma * E])))
        return Js[0].item(), ((Js[1:] - Js[0])[:, None, None] * E).mean(0) / sigma
    Fp, Fm = core.finite_difference_features(problem, x, eps)
    return score.J(problem.features(x[None]))[0].item(), ((score.J(Fp) - score.J(Fm)) / (2 * eps)).view_as(x)


def plan_gd(problem, x0):
    """From the previous plan, GD_ITERS iterations of: the gradient g of J at x, then one step x - lr g with
    lr = GD_LR, projected onto the box. The gradient (gd_gradient): by central differences at GD_EPS (2n rollouts,
    + 1 for J(x)); or, with GD_SIGMA > 0, the sampled gradient of the Gaussian-smoothed J (GD_SAMPLES + 1 rollouts),
    sigma starting at GD_SIGMA and multiplied by GD_SIGMA_DECAY after every gradient.
    Returns the best point seen (its J is known: the next gradient's J(x))."""
    score = problem.score
    x = x0.clamp(-problem.box, problem.box)
    lr, K, eps = core.env("GD_LR", 0.3), core.env("GD_ITERS", 10), core.env("GD_EPS", 0.01)
    sigma, samples, decay = core.env("GD_SIGMA", 0.0), core.env("GD_SAMPLES", 32), core.env("GD_SIGMA_DECAY", 0.7)
    best_J, best_x = float("inf"), x
    for _ in range(K):
        J0, g = gd_gradient(problem, x, eps, sigma, samples)
        sigma *= decay
        if J0 < best_J:
            best_J, best_x = J0, x
        core.TRACE.append((core.ROLLOUTS, best_J))
        x = core.project((x - lr * g)[None], problem.box, problem.maxnorm)[0]
    J = score.J(problem.features(x[None]))[0].item()  # the last step, not yet scored
    if J < best_J:
        best_J, best_x = J, x
    core.TRACE.append((core.ROLLOUTS, best_J))
    return best_x, None
