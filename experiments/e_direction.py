"""Equal-magnitude velocity errors on the eight-mode transport problem.

This stage reads the NEW teacher analysis, calibrates one common scale, and
regenerates Table 2 and Figure 5 without fitting another network.
"""
import csv
import json
import math
import platform
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from matplotlib.patches import Circle

from common import ROOT, SEEDS, output_dir, plt


SIGMA = 0.25
D = torch.float64
# Use exact double-precision circle geometry in the ODE, but reproduce the
# original report's float32 random draws and target samples before promotion.
def centers(dtype):
    theta = 2 * math.pi * torch.arange(8, dtype=dtype) / 8
    return 2 * torch.stack((theta.cos(), theta.sin()), dim=1)


MU = centers(D)
MU32 = centers(torch.float32)
angles = math.pi * torch.arange(64, dtype=D) / 64
DIRECTIONS = torch.stack((angles.cos(), angles.sin()))
# Coefficients of score and rotated score in units of alpha.
FULL = {"oracle": (0., 0.), "score+": (1., 0.), "turn+": (0., 1.),
        "score-": (-1., 0.), "turn-": (0., -1.)}
HALF = {key + "/2": (a/2, b/2) for key, (a, b) in FULL.items() if key != "oracle"}


def rng(seed):
    return torch.Generator().manual_seed(seed)


def target(n, g):
    c = torch.randint(8, (n,), generator=g)
    return MU32[c] + SIGMA * torch.randn(n, 2, generator=g)


def heldout(seed, offset, n=8192):
    g = rng(seed + offset)
    z = torch.randn(n, 2, generator=g)
    x = target(n, g)
    t = torch.rand(n, 1, generator=g)
    return ((1-t)*z+t*x).double(), t.double(), (x-z).double()


def test_data(seed, n):
    return (torch.randn(n, 2, generator=rng(seed+300)).double(),
            target(n, rng(seed+400)).double(), target(n, rng(seed+500)).double())


# Rotated score current, following Hines (2026), Eq. (5).
def rotate(x):
    return torch.stack((-x[:, 1], x[:, 0]), dim=1)


def components(x, t):
    """Return v*, score and E[mu_C|x,t]. Time may be a scalar or (n,1).
    Equal-radius centers let us cancel all c-independent terms in the logits.
    """
    var = (1-t)**2 + (SIGMA*t)**2
    weights = torch.softmax((x @ MU.T) * (t / var), dim=1)
    m = weights @ MU
    score = (t*m - x) / var
    return m + (1-t-SIGMA**2*t)*score, score, m


def velocity(x, t, a, b):
    v, s, _ = components(x, t)
    return v + a*s + b*rotate(s)


def solve(z, groups, alpha, steps, keep=0):
    """Batched classical RK4. Each field is evaluated on its OWN moving states."""
    keys = list(groups)
    coeff = torch.tensor(list(groups.values()), dtype=D) * alpha
    a, b = (u.repeat_interleave(len(z))[:, None] for u in coeff.T)
    x = z.repeat(len(keys), 1)
    trace = []
    h = 1. / steps
    for i in range(steps):
        if keep:
            trace.append(x.view(len(keys), len(z), 2)[:, :keep].clone())
        t = i*h
        k1 = velocity(x, t, a, b)
        k2 = velocity(x + (h/2)*k1, t+h/2, a, b)
        k3 = velocity(x + (h/2)*k2, t+h/2, a, b)
        k4 = velocity(x + h*k3, t+h, a, b)
        x = x + (h/6)*(k1+2*k2+2*k3+k4)
    assert torch.isfinite(x).all()
    ends = x.view(len(keys), len(z), 2)
    if keep:
        trace.append(ends[:, :keep].clone())
    return dict(zip(keys, ends, strict=True)), (torch.stack(trace) if keep else None)


def displacement(y, reference):
    return float((y-reference).square().sum(1).mean().sqrt())


def metrics(y, ref_sorted):
    radii2, ids = (y[:, None] - MU).square().sum(2).min(dim=1)
    freq = torch.bincount(ids, minlength=8).double() / len(y)
    return dict(near=float((radii2 <= (2*SIGMA)**2).double().mean()),
                sliced_w1=float(((y @ DIRECTIONS).sort(dim=0).values-ref_sorted).abs().mean()),
                mode_tv=float((freq-1/8).abs().sum()/2),
                radial_rms=float(radii2.mean().sqrt()), mode_frequencies=freq.tolist())


def calibration(ref):
    # One pooled scale for all seeds and both directions. No test results enter.
    k = mean(float(components(x, t)[1].square().mean())
             for x, t, _ in (heldout(s, 200) for s in SEEDS))
    goal = mean(d['field_mse'] for d in ref['decomposition'])
    alpha = (goal/k)**0.5
    checks = []
    for split, offset in [('calibration', 200), ('independent', 1700)]:
        for seed in SEEDS:
            x, t, w = heldout(seed, offset)
            v, score, _ = components(x, t)
            for name, (a, b) in {**FULL, **HALF}.items():
                perturbed = velocity(x, t, alpha*a, alpha*b)
                delta = perturbed - v
                pred = (alpha**2*(a*a+b*b))*score.square().sum(1)
                maxerr = float((delta.square().sum(1)-pred).abs().max())
                assert maxerr < 1e-12
                checks.append(dict(seed=seed, group=name, split=split,
                                   field_mse=float(delta.square().mean()),
                                   label_mse=float((perturbed-w).square().mean()),
                                   max_pointwise_sq_error=maxerr))
    return dict(alpha=alpha, score_energy=k, teacher_mse=goal, checks=checks)


def batch(seed, n, steps, groups, alpha, path, save_trace=False):
    z, reference, direct = test_data(seed, n)
    ends, trace = solve(z, groups, alpha, steps, keep=24 if save_trace else 0)
    sorted_ref = (reference @ DIRECTIONS).sort(dim=0).values
    rows = []
    data = dict(z=z.numpy(), reference=reference.numpy(), direct=direct.numpy())
    if trace is not None:
        data.update(trace=trace.numpy(), groups=np.array(list(groups)))
    for name, y in ends.items():
        data[name] = y.numpy()
        rows.append(dict(seed=seed, steps=steps, group=name, n=n,
                         displacement=displacement(y, ends['oracle']), **metrics(y, sorted_ref)))
    if steps == 128:
        rows.append(dict(seed=seed, steps=0, group="direct", n=n,
                         displacement=None, **metrics(direct, sorted_ref)))
    np.savez_compressed(path/f"s{seed}_rk{steps}.npz", **data)
    return rows, ends


@torch.inference_mode()
def run(dest):
    arrays = dest / "arrays"
    arrays.mkdir(exist_ok=True)
    base_path = ROOT / "runs" / "E-followup" / "base" / "metrics.json"
    ref = json.loads(base_path.read_text("utf8"))
    if [d["seed"] for d in ref["decomposition"]] != list(SEEDS):
        raise ValueError("Use the three teacher runs for the calibration.")
    elapsed = perf_counter()
    cal = calibration(ref)
    alpha = cal['alpha']
    print(f"alpha={alpha:.12g}, K={cal['score_energy']:.10f}", flush=True)
    result = dict(environment=dict(python=platform.python_version(), torch=torch.__version__,
                                   numpy=np.__version__, threads=torch.get_num_threads(),
                                   platform=platform.platform(), device='cpu', precision='float64'),
                  design=dict(groups={**FULL, **HALF}, original_seeds=SEEDS, extra_seeds=list(range(1001,1013)),
                              offsets=dict(z=300, target=400, direct=500, calibration=200, holdout=1700),
                              validation_size=8192, test_size=2048, replication_size=4096,
                              steps=[128,256,512], projections=64, radius=0.5),
                  calibration=cal, main=[], refinement=[], extra=[])
    for seed in SEEDS:
        previous = {}
        for steps in (128, 256, 512):
            groups = {**FULL, **HALF} if steps == 128 else FULL
            rows, ends = batch(seed, 2048, steps, groups, alpha, arrays, steps == 128)
            result['main'].extend(rows)
            for key in FULL:
                for old, saved in previous.items():
                    result['refinement'].append(dict(seed=seed, group=key, coarse=old, fine=steps,
                                                     rmse=displacement(saved[key],ends[key]),
                                                     max_shift=float((saved[key]-ends[key]).norm(dim=1).max())))
            previous[steps] = ends
            print(f"Main {seed} / {steps}  near %", [round(100*r['near'], 3) for r in rows],
                  f"elapsed {perf_counter()-elapsed:.1f}s", flush=True)
    for seed in result['design']['extra_seeds']:
        rows, _ = batch(seed, 4096, 128, FULL, alpha, arrays)
        result['extra'].extend(rows)
        print(f"Independent batch {seed}  elapsed {perf_counter()-elapsed:.1f}s", flush=True)
    (dest/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print('Finished', dest.name)


KEYS = ['near', 'sliced_w1', 'mode_tv', 'radial_rms', 'displacement', 'mode_change']
# t_(.975,11) for the 12 independent pairs. No individual particles used as replicates.
T11 = 2.200985160082949


def write_csv(file, rows):
    with file.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def assignment(x):
    # This regular octagon partitions the plane into eight equal sectors.
    return np.rint(np.arctan2(x[:, 1], x[:, 0]) * 4/np.pi).astype(int) % 8


def summarize(dest):
    data = json.loads((dest/'metrics.json').read_text('utf8'))
    summary, paired, raw, radii = [], [], [], []
    for part in ['main', 'extra']:
        rows = data[part]
        for seed in sorted({r['seed'] for r in rows}):
            for steps in sorted({r['steps'] for r in rows if r['steps']}):
                # Exploratory check added after seeing matching frequency TV.
                with np.load(dest/'arrays'/f's{seed}_rk{steps}.npz') as arr:
                    base = assignment(arr['oracle'])
                    for r in rows:
                        if r['seed'] == seed and r['steps'] == steps:
                            r['mode_change'] = float(np.mean(assignment(arr[r['group']]) != base))
                    if part == 'extra' and steps == 128:
                        for g in [*FULL, 'direct']:
                            d = np.linalg.norm(arr[g][:,None]-MU.numpy(),axis=2).min(axis=1)
                            radii.append(dict(seed=seed, group=g, within_025=np.mean(d<=.25),
                                              within_050=np.mean(d<=.5),within_075=np.mean(d<=.75)))
        for r in rows:
            raw.append(dict(part=part, **{k:v for k, v in r.items() if k not in ('mode_frequencies','mode_change')},
                            mode_change=r.get('mode_change')))
        for g in [*FULL, *HALF, 'direct']:
            selection = [r for r in rows if r['steps'] <= 128 and r['group']==g]
            if not selection:
                continue
            for key in KEYS:
                if selection[0].get(key) is None:
                    continue
                values = [r[key] for r in selection]
                record = dict(part=part, group=g, metric=key, count=len(values),
                              mean=mean(values), sd=stdev(values))
                summary.append(record)
                if g in ['oracle','direct'] or key in ['displacement','mode_change']:
                    continue
                base = {r['seed']:r[key] for r in rows if r['group']=='oracle' and r['steps']==128}
                delta = [r[key]-base[r['seed']] for r in selection]
                lo = hi = None
                if part=='extra':
                    assert len(delta)==12
                    half = T11*stdev(delta)/len(delta)**.5
                    lo, hi = mean(delta)-half, mean(delta)+half
                paired.append(dict(part=part, group=g, metric=key, count=len(delta),
                                   mean=mean(delta), sd=stdev(delta), lo95=lo, hi95=hi))
    write_csv(dest/'per_seed.csv', raw)
    write_csv(dest/'radii.csv', radii)
    write_csv(dest/'statistics.csv', summary)
    write_csv(dest/'paired.csv', paired)
    write_csv(dest/'field_checks.csv', data['calibration']['checks'])
    write_csv(dest/'refinement.csv',data['refinement'])
    print('main / mean and sample SD')
    for g in [*FULL, *HALF,'direct']:
        sub = [r for r in summary if r['part']=='main' and r['group']==g]
        print(g, ' '.join(f"{r['metric']}={r['mean']:.6f}+/-{r['sd']:.6f}" for r in sub))
    print('extra / paired differences vs oracle, t intervals df=11')
    for r in paired:
        if r['part']=='extra' and r['metric'] in ['near','sliced_w1']:
            print(r['group'],r['metric'], *(round(r[k],8) for k in ['mean','lo95','hi95']))


def plot_control(dest):
    """Three matched examples from seed 11. Both omitted signs remain in Table 2."""
    labels = [('oracle', 'Analytic field', '#293643'),
              ('score-', r'Against the score  $-\alpha s_t$', '#ad452d'),
              ('turn-', r'Rotated  $-\alpha J s_t$', '#12756d')]
    fig, axes = plt.subplots(2, 3, figsize=(6.62, 4.58))
    fig.subplots_adjust(wspace=.055, hspace=.07, top=.90, bottom=.06, left=.08, right=.99)
    with np.load(dest/'arrays'/'s11_rk128.npz') as data:
        for col,(name,title,color) in enumerate(labels):
            top,bottom = axes[:,col]
            for ax in (top,bottom):
                ax.set_aspect('equal')
                ax.set(xlim=(-3.62,3.62),ylim=(-3.62,3.62),xticks=[],yticks=[])
                for spine in ax.spines.values():
                    spine.set_color('#bac4cf')
                    spine.set_linewidth(.7)
                for center in MU.numpy():
                    ax.add_patch(Circle(center,.5,fill=False,lw=.8,ec='#8896a3',zorder=2))
            paths = data['trace'][:,list(data['groups']).index(name)]
            top.set_title(title,fontsize=11.5,pad=7)
            top.plot(paths[:,:,0],paths[:,:,1],color=color,lw=.9)
            top.scatter(*paths[0].T,s=10,facecolor='white',edgecolors='black',lw=.65,zorder=4)
            top.scatter(*paths[-1].T,s=10,c=color,zorder=4)
            bottom.scatter(*data[name].T,s=1.95,alpha=.64,c=color,lw=0)
    axes[0,0].set_ylabel('Trajectories',fontsize=11)
    axes[1,0].set_ylabel('Endpoints',fontsize=11)
    fig.savefig(dest/'e_direction.png',dpi=310,bbox_inches='tight',pad_inches=.06,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    folder = output_dir('E-direction')
    run(folder)
    summarize(folder)
    plot_control(folder)
