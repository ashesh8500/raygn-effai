"""Sampling planners: MPPI and CMA-ES. Each is plan(problem, x0) -> (x, sims), see core.py."""

import torch

if __package__:
    from . import core
else:
    import core


# ── MPPI: every sample weighted by exp(-J / temperature) ───────────────────────────────────────────


def plan_mppi(problem, x0):
    """From the previous plan, MPPI_ITERS iterations of: MPPI_SAMPLES perturbations
    eps_i ~ N(0, sigma^2 I), weights softmax(-(J_i - J_min) / tau), a <- a + sum_i w_i eps_i, projected onto the
    box; sigma multiplied by MPPI_DECAY after each. tau = MPPI_TEMP times the std of the batch's J, so that one
    setting works whatever the scale of J. The samples are not projected: beyond the box the model sees them
    clipped."""
    score = problem.score
    x = x0.clamp(-problem.box, problem.box)
    M, K = core.env("MPPI_SAMPLES", 32), core.env("MPPI_ITERS", 10)
    sigma, decay, temp = core.env("MPPI_SIGMA", 0.2), core.env("MPPI_DECAY", 0.7), core.env("MPPI_TEMP", 0.1)
    for _ in range(K):
        E = torch.randn(M, *x.shape, device=x.device) * sigma
        Js = score.J(problem.features(x[None] + E))
        w = torch.softmax(-(Js - Js.min()) / (temp * Js.std().clamp_min(1e-12)), 0)
        x = core.project((x + (w[:, None, None] * E).sum(0))[None], problem.box, problem.maxnorm)[0]
        sigma *= decay
        core.TRACE.append((core.ROLLOUTS, Js.min().item()))
    return x, None


# ── CMA-ES, as in Hansen's tutorial ────────────────────────────────────────────────────────────────


def plan_cmaes(problem, x0):
    """From the previous plan, CMA_ITERS generations of CMA_SAMPLES (lambda) samples of N(m, sigma^2 C), sigma
    starting at CMA_SIGMA; the standard default weights and learning rates for dimension n (Hansen 2016, "The CMA
    evolution strategy: a tutorial", table 1), in float64 on the planner's device. Samples are projected onto the
    box before they are scored (the mean update uses the projected points). Returns the best point seen."""
    score = problem.score
    x0 = x0.clamp(-problem.box, problem.box)
    shape, n, dev = x0.shape, x0.numel(), x0.device
    lam, K, sigma = core.env("CMA_SAMPLES", 32), core.env("CMA_ITERS", 10), core.env("CMA_SIGMA", 0.1)
    mu = lam // 2
    w = torch.log(torch.tensor(mu + 0.5, dtype=torch.float64)) - torch.log(torch.arange(1, mu + 1, dtype=torch.float64))
    w = (w / w.sum()).to(dev)
    mueff = 1 / (w**2).sum().item()
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, (((mueff - 1) / (n + 1)) ** 0.5) - 1) + cs
    chiN = n**0.5 * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = x0.flatten().double()
    C, pc, ps = torch.eye(n, dtype=torch.float64, device=dev), torch.zeros(n, dtype=torch.float64, device=dev), \
        torch.zeros(n, dtype=torch.float64, device=dev)
    best_J, best_x = float("inf"), x0
    for g in range(1, K + 1):
        eigval, B = torch.linalg.eigh(C)
        D = eigval.clamp_min(1e-20).sqrt()
        Z = torch.randn(lam, n, dtype=torch.float64, device=dev)
        Y = (Z * D) @ B.T  # ~ N(0, C)
        X = core.project((m + sigma * Y).float().view(lam, *shape), problem.box, problem.maxnorm)
        Js = score.J(problem.features(X))
        order = torch.argsort(Js)
        if Js[order[0]].item() < best_J:
            best_J, best_x = Js[order[0]].item(), X[order[0]]
        Xs = X.view(lam, n).double()[order[:mu]]
        m_old, m = m, (w[:, None] * Xs).sum(0)
        y_w = (m - m_old) / sigma
        Cinvsqrt = B @ torch.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + (cs * (2 - cs) * mueff) ** 0.5 * (Cinvsqrt @ y_w)
        hsig = float(ps.norm() / (1 - (1 - cs) ** (2 * g)) ** 0.5 / chiN < 1.4 + 2 / (n + 1))
        pc = (1 - cc) * pc + hsig * (cc * (2 - cc) * mueff) ** 0.5 * y_w
        Yk = (Xs - m_old) / sigma
        C = ((1 - c1 - cmu) * C + c1 * (torch.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (w[:, None, None] * Yk[:, :, None] * Yk[:, None, :]).sum(0))
        C = (C + C.T) / 2
        sigma *= float(torch.exp(torch.tensor((cs / damps) * (ps.norm().item() / chiN - 1))))
        core.TRACE.append((core.ROLLOUTS, best_J))
    return best_x, None
