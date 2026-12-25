"""E. Compare integration budgets for a fixed learned transport field."""

import math
from statistics import median
from time import perf_counter

import numpy as np
import torch

from common import COLORS, SEEDS, generator, mlp, optimizer_step, output_dir, plt, save_figure, save_results, total_variation

STEPS, BATCH, N_EVAL, N_VAL = 4500, 384, 2048, 8192
SIGMA, RADIUS, MODES = .25, 2., 8
# Eight equiprobable components lie on a radius-2 circle. The network never sees their IDs.
angles = 2 * math.pi * torch.arange(MODES) / MODES
CENTERS = RADIUS * torch.stack((angles.cos(), angles.sin()), dim=1)
# Opposite slicing directions give the same distance, so only [0, pi) is needed.
projections = math.pi * torch.arange(64) / 64
DIRECTIONS = torch.stack((projections.cos(), projections.sin()))


# A uniform component label followed by independent Gaussian noise regenerates the data.
def target(n, rng):
    mixture = torch.randint(MODES, (n,), generator=rng)
    return CENTERS[mixture] + SIGMA * torch.randn(n, 2, generator=rng)


# One independent pair yields a supervised state and velocity without solving an ODE.
def velocity_data(n, rng):
    z = torch.randn(n, 2, generator=rng)
    x = target(n, rng)
    time = torch.rand(n, 1, generator=rng)
    return (1-time) * z + time * x, time, x-z


# For each component, condition W = X - Z on its interpolated state.
# The softmax mixes component velocities using posterior probabilities over centers.
def oracle(points, time):
    time = torch.as_tensor(time).reshape(-1, 1, 1)
    # Broadcast scalar or per-example times over [batch, component, coordinate].
    variance = (1-time).square() + SIGMA**2 * time.square()
    delta = points[:, None] - time * CENTERS
    log_weight = -delta.square().sum(-1, keepdim=True) / (2*variance)
    # Cov(W, U_t 
    #  C) / Var(U_t 
    #  C) is a scalar here because both covariances are isotropic.
    slope = (SIGMA**2 * time - (1-time)) / variance
    return (log_weight.softmax(dim=1) * (CENTERS + slope * delta)).sum(dim=1)


# Integrate on [0, 1]. Euler, Heun and classical RK4 need 1, 2 and 4 calls per step.
# Tracing includes the start and does not trigger extra evaluations.
def integrate(field, initial, steps, scheme, trace_n=0):
    points = initial
    h = 1 / steps
    paths = [points[:trace_n]] if trace_n else []
    for step in range(steps):
        time = step*h
        k1 = field(points, time)
        if scheme == "euler":
            points = points + h*k1
        elif scheme == "heun":
            k2 = field(points + h*k1, time+h)
            points = points + (h/2)*(k1+k2)
        else:
            k2 = field(points + (h/2)*k1, time+h/2)
            k3 = field(points + (h/2)*k2, time+h/2)
            k4 = field(points + h*k3, time+h)
            points = points + (h/6)*(k1+2*k2+2*k3+k4)
        if trace_n:
            paths.append(points[:trace_n])
    return points, torch.stack(paths).numpy() if paths else None


# Average squared Euclidean distance over starts. Velocity MSE instead averages coordinates.
def endpoint_rmse(left, right):
    return float((left-right).square().sum(1).mean().sqrt())


# Equal-size samples permit exact 1D empirical W1 via matched sorted ranks.
def sliced_wasserstein(points, true_sorted):
    projected = (points @ DIRECTIONS).sort(dim=0).values
    return float((projected - true_sorted).abs().mean())


# Use all points for TV, including those beyond the 2-sigma concentration threshold.
def mode_statistics(points):
    radii = (points[:, None, :] - CENTERS).square().sum(2).sqrt()
    distance, assigned = radii.min(1)
    frequencies = (torch.bincount(assigned, minlength=MODES) / len(points)).numpy()
    return dict(mode_frequencies=frequencies.tolist(), mode_tv=total_variation(frequencies, np.full(MODES, 1/MODES)),
                within_two_sigma=float((distance <= 2*SIGMA).float().mean()))


# Discard one warm-up and time only integration. Keep individual trials for audit.
def timed_solve(field, initial, steps, scheme, repeats):
    integrate(field, initial, steps, scheme)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        endpoints, _ = integrate(field, initial, steps, scheme)
        times.append(1000*(perf_counter()-start))
    return endpoints, median(times), times


def main():
    output = output_dir("E")
    # At t=0 and t=1 the unseen independent endpoint has zero conditional mean.
    check = torch.randn(32, 2, generator=generator(701))
    assert torch.allclose(oracle(check, 0), -check, atol=1e-6)
    assert torch.allclose(oracle(check, 1), check, atol=1e-6)
    rows, curves, panels, traces = [], [], {}, None
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = mlp(3, 2, width=96)
        opt = torch.optim.Adam(model.parameters(), lr=.0015)
        # The data stream is independent of initialization and the fixed validation set.
        training = generator(seed+100)
        val_pts, val_t, val_target = velocity_data(N_VAL, generator(seed+200))
        val_field = oracle(val_pts, val_t)
        begin = perf_counter()
        for step in range(1, STEPS+1):
            points, t, v = velocity_data(BATCH, training)
            loss = (model(torch.cat((points, t), dim=1)) - v).square().mean()
            optimizer_step(opt, loss)
            if step in (1, 500, 1500, 3000, STEPS):
                with torch.no_grad():
                    pred = model(torch.cat((val_pts, val_t), dim=1))
                    curves.append(dict(seed=seed, step=step, train_pair_mse=loss.item(),
                                       validation_pair_mse=float((pred-val_target).square().mean()),
                                       oracle_field_mse=float((pred-val_field).square().mean()),
                                       oracle_pair_mse=float((val_field-val_target).square().mean())))
        elapsed = perf_counter()-begin
        curves[-1]["train_seconds"] = elapsed
        torch.save(model.state_dict(), output / f"velocity_{seed}.pt")

        def field(points, time):
            return model(torch.cat((points, torch.full_like(points[:, :1], time)), dim=1))

        with torch.inference_mode():
            # Reuse these starts and reference draws across solvers and students.
            # A second target draw measures finite-sample variation of sliced W1.
            initial = torch.randn(N_EVAL, 2, generator=generator(seed+300))
            truth = target(N_EVAL, generator(seed+400))
            independent_truth = target(N_EVAL, generator(seed+500))
            true_sorted = (truth @ DIRECTIONS).sort(dim=0).values
            # Compare a numerical refinement of the same field before comparing to the analytic field.
            reference, rk_ms, rk_times = timed_solve(field, initial, 128, "rk4", 3)
            fine, _ = integrate(field, initial, 256, "rk4")
            numerics_floor = endpoint_rmse(fine, reference)
            assert numerics_floor < 0.01
            target_oracle, _ = integrate(oracle, initial, 128, "rk4")
            for method, points, nfe, ms, times in (
                ("truth_mc", independent_truth, None, None, None),
                ("oracle_rk4", target_oracle, None, None, None),
                ("rk4_128", reference, 512, rk_ms, rk_times),
            ):
                rows.append(dict(seed=seed, method=method, nfe=nfe, milliseconds=ms, timing_trials_ms=times,
                                 sliced_w1=sliced_wasserstein(points,true_sorted), **mode_statistics(points),
                                 rmse_vs_learned_rk4=None if nfe is None else 0.0,
                                 rk4_128_vs_256_rmse=numerics_floor if nfe else None))
            for steps in (8, 32):
                points, ms, times = timed_solve(field, initial, steps, "euler", 5)
                rows.append(dict(seed=seed, method=f"euler_{steps}", nfe=steps, milliseconds=ms, timing_trials_ms=times,
                                 sliced_w1=sliced_wasserstein(points,true_sorted), **mode_statistics(points),
                                 rmse_vs_learned_rk4=endpoint_rmse(points, reference), rk4_128_vs_256_rmse=None))
                if seed == SEEDS[0]:
                    panels[f"Euler {steps}"] = points.numpy()
            if seed == SEEDS[0]:
                panels.update({"Target sample": truth.numpy(), "Learned RK4": reference.numpy(), "Analytic field": target_oracle.numpy()})
                _, traces = integrate(field, initial[:24], 128, "rk4", trace_n=24)
        print(f"E seed={seed} train_s={elapsed:.2f} rk4_refinement_rmse={numerics_floor:.2e}", flush=True)

    figure, axes = plt.subplots(2, 3, figsize=(9.4, 6.15), layout="constrained")
    for index, (ax, title) in enumerate(zip(axes.flatten(), ("Target sample", "Euler 8", "Euler 32", "Analytic field", "Learned RK4", "Learned example paths"))):
        if title in panels:
            x = panels[title]
            ax.scatter(x[:,0], x[:,1], s=3, alpha=.24, color=COLORS[index % len(COLORS)])
        else:
            ax.plot(traces[:,:,0], traces[:,:,1], color=COLORS[2], alpha=.5, linewidth=.75)
            ax.scatter(traces[0,:,0], traces[0,:,1], s=7, color=COLORS[0], label="Start")
            ax.scatter(traces[-1,:,0], traces[-1,:,1], s=7, color=COLORS[1], label="End")
            ax.legend(frameon=False, fontsize=7)
        ax.scatter(CENTERS[:,0], CENTERS[:,1], marker="+", color="black", linewidth=.7, s=16)
        ax.set(title=title, xlim=(-3.3,3.3), ylim=(-3.3,3.3), aspect="equal", xlabel="x1", ylabel="x2")
    save_figure(figure, output, "transport")
    save_results(output, dict(steps=STEPS, batch=BATCH, validation_pairs=N_VAL, n_eval=N_EVAL, sigma=SIGMA,
                              radius=RADIUS, modes=MODES, directions=64, lr=.0015,
                              euler_steps=(8,32), rk4_reference_steps=128, rk4_check_steps=256), rows, curves=curves)


if __name__ == "__main__":
    main()
