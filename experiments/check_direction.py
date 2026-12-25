"""Independent expressions for density, oracle and endpoint metrics. Read-only on results."""
import csv
import json
import math
from statistics import mean, stdev
import numpy as np
import torch
from e_direction import ROOT, FULL, HALF, D, components, velocity, rotate, heldout, test_data


def close(x, y, atol=2e-12):
    np.testing.assert_allclose(x, y, rtol=0, atol=atol)


def check_pde(alpha):
    # Differentiate the normalized Gaussian mixture, without the simplified logits in e_direction.py.
    q = torch.arange(8,dtype=D)*math.pi/4
    mu = 2*torch.stack([q.cos(), q.sin()],dim=1)
    g = torch.Generator().manual_seed(8109)
    t = torch.linspace(0, 1, 21, dtype=D).repeat_interleave(32)[:, None].requires_grad_()
    x = (torch.randn((len(t),2),dtype=D,generator=g)*1.15).requires_grad_()
    a2 = (1-t)**2 + t**2/16
    delta = x[:,None] - t[:,:,None]*mu
    l = -delta.square().sum(-1)/(2*a2) - torch.log(16*math.pi*a2)
    logp = torch.logsumexp(l,dim=1)
    def grad(y,z):
        return torch.autograd.grad(y.sum(),z,create_graph=True)[0]
    def div(v):
        return sum(grad(v[:,j],x)[:,j] for j in range(2))
    score = grad(logp,x)
    post = l.softmax(1)
    slope = (t/16 - (1-t))/a2
    v_cond = (post[:,:,None]*(mu+slope[:,:,None]*delta)).sum(1)
    v, s, _ = components(x,t)
    err_s, err_v = (score-s).abs().max(),(v-v_cond).abs().max()
    assert max(err_s,err_v)<1.e-11
    close(components(x,0.)[0].detach().numpy(),-x.detach().numpy())
    close(components(x,1.)[0].detach().numpy(), x.detach().numpy())
    lap_over_p = (post*(delta.square().sum(2)/a2.square()-2/a2)).sum(1)
    residuals = {}
    for name,(a,b) in FULL.items():
        u = velocity(x,t,alpha*a,alpha*b)
        residual = grad(logp,t)[:,0]+div(u)+(score*u).sum(1)
        difference = residual - alpha*a*lap_over_p
        assert difference.abs().max()<1.e-9
        residuals[name] = float(difference.detach().abs().max())
    assert float(lap_over_p.detach().abs().max())>1.
    print('PDE: 672 points. Max oracle and score differences', float(err_v.detach()), float(err_s.detach()))
    print('Max abs residual minus expected alpha*a*Laplacian(p)/p:',residuals)


def replay(ref, data):
    alpha = data['calibration']['alpha']
    checks = data['calibration']['checks']
    assert len(checks)==54
    for row in checks:
        x,t,w = heldout(row['seed'],200 if row['split']=='calibration' else 1700)
        v,s,_ = components(x,t)
        a,b = data['design']['groups'][row['group']]
        y = v+alpha*(a*s+b*rotate(s))
        close(row['label_mse'],float((y-w).square().mean()))
        close(row['field_mse'],float((y-v).square().mean()))
    target = mean(r['field_mse'] for r in ref['decomposition'])
    for g in FULL:
        if g!='oracle':
            close(mean(r['field_mse'] for r in checks if r['group']==g and r['split']=='calibration'),target)
    print('54 field / label comparisons. Max pointwise squared-norm error',
          max(r['max_pointwise_sq_error'] for r in checks))
    # Recompute all endpoint metrics from saved points using independent NumPy expressions.
    phi=np.pi*np.arange(8)/4
    c=2*np.c_[np.cos(phi),np.sin(phi)]
    theta=np.arange(64)*np.pi/64
    directions=np.stack((np.cos(theta),np.sin(theta)))
    rows = data['main']+data['extra']
    assert len(data['main'])==60 and len(data['extra'])==72
    endpoints={}
    matches=[]
    changed={}
    for part in ['main','extra']:
        seeds = [11,23,37] if part=='main' else list(range(1001,1013))
        for seed in seeds:
            n = 2048 if part=='main' else 4096
            z,reference,direct=test_data(seed,n)
            sy = np.sort(reference.numpy()@directions,axis=0)
            for steps in ([128,256,512] if part=='main' else [128]):
                group_set = set(FULL)
                if steps==128:
                    group_set.add('direct')
                    if part=='main':
                        group_set.update(HALF)
                measured = [r for r in rows if r['seed']==seed and (r['steps'] or 128)==steps]
                assert set(r['group'] for r in measured)==group_set
                with np.load(dest/'arrays'/f's{seed}_rk{steps}.npz') as arr:
                    for k, a in zip(['z','reference','direct'],[z,reference,direct]):
                        np.testing.assert_array_equal(arr[k],a.numpy())
                    y0=arr['oracle']
                    base_id=np.argmin(np.linalg.norm(y0[:,None]-c,axis=2),axis=1)
                    if part=='main' and steps==128:
                        for j,key in enumerate(arr['groups']):
                            close(arr['trace'][0,j],arr['z'][:24])
                            close(arr['trace'][-1,j],arr[key][:24])
                    for r in measured:
                        g=r['group']
                        y=arr[g]
                        assert y.shape==(n,2)
                        dist=np.linalg.norm(y[:,None]-c,axis=2)
                        ids=dist.argmin(axis=1)
                        freq=np.bincount(ids,minlength=8)/n
                        close(np.mean(dist.min(axis=1)<=0.5),r['near'])
                        close(np.mean(np.abs(np.sort(y@directions,axis=0)-sy)),r['sliced_w1'])
                        close(np.sqrt(np.mean(np.min(dist,axis=1)**2)), r['radial_rms'])
                        close(freq,r['mode_frequencies'])
                        close(np.abs(freq-.125).sum()/2,r['mode_tv'])
                        if g!='direct':
                            close(np.linalg.norm(y-y0)/np.sqrt(n),r['displacement'])
                            changed[(seed,steps,g)]=np.mean(ids!=base_id)
                            if part=='main':
                                endpoints[(seed,steps,g)]=y
                        if part=='main' and steps==128 and g in ['oracle','direct']:
                            old=next(x for x in ref['baseline'] if x['seed']==seed and
                                     x['solver']==('Analytic RK4' if g=='oracle' else 'Truth MC'))
                            close(r['near'],old['within_two_sigma'])
                            close(r['mode_tv'],old['mode_tv'])
                            matches.append(abs(r['sliced_w1']-old['sliced_w1']))
    print('Rebuilt 132 rows. Reference Q and mode TV agree, max sliced W1 difference',max(matches))
    assert max(matches)<1e-6
    assert len(data['refinement'])==45
    for r in data['refinement']:
        a,b=[endpoints[(r['seed'],r[k],r['group'])] for k in ('coarse','fine')]
        dd=np.linalg.norm(a-b,axis=1)
        close(r['rmse'],np.sqrt(np.mean(dd**2)))
        close(r['max_shift'],max(dd))
    for key in ['near','sliced_w1','mode_tv']:
        diff = []
        for seed in [11,23,37]:
            for name in FULL:
                vals=[r[key] for r in data['main'] if r['seed']==seed and r['group']==name]
                diff.append(max(vals)-min(vals))
        print('Maximum 128/256/512 variation',key,max(diff))
    for k in ['rmse','max_shift']:
        print('Worst refinement',k,max(r[k] for r in data['refinement']))
    with (dest/'statistics.csv').open(encoding='utf8') as file:
        for row in csv.DictReader(file):
            g,k=row['group'],row['metric']
            vals=[r[k] if k!='mode_change' else changed[(r['seed'],128,g)]
                  for r in data[row['part']] if r['group']==g and r['steps']<=128]
            close(mean(vals),float(row['mean']))
            close(stdev(vals),float(row['sd']))
    with (dest/'paired.csv').open(encoding='utf8') as file:
        for row in csv.DictReader(file):
            g,k=row['group'],row['metric']
            vals=[r for r in data[row['part']] if r['steps']==128]
            v=lambda label: np.array([r[k] for r in sorted(vals,key=lambda x:x['seed']) if r['group']==label])
            d=v(g)-v('oracle')
            close(d.mean(),float(row['mean']))
            close(d.std(ddof=1),float(row['sd']))
            if row['part']=='extra':
                for sign,field in [(-1,'lo95'),(1,'hi95')]:
                    close(d.mean()+sign*2.200985160082949*d.std(ddof=1)/np.sqrt(12),float(row[field]))
    with (dest/'radii.csv').open(encoding='utf8') as file:
        radii=list(csv.DictReader(file))
        assert len(radii)==72
        for row in radii:
            seed=int(row['seed'])
            with np.load(dest/'arrays'/f's{seed}_rk128.npz') as ar:
                d=np.linalg.norm(ar[row['group']][:,None]-c,axis=2).min(axis=1)
                for tag,rd in [('025',.25),('050',.5),('075',.75)]:
                    close(float(row['within_'+tag]),np.mean(d<=rd))
    print('All summaries, post-hoc mode changes and paired intervals passed.')


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run checks without -O.")
    dest = ROOT / "runs" / "E-direction"
    data = json.loads((dest / "metrics.json").read_text("utf8"))
    base = json.loads((ROOT / "runs" / "E-followup" / "base" / "metrics.json").read_text("utf8"))
    check_pde(data["calibration"]["alpha"])
    replay(dict(decomposition=base["decomposition"],
                baseline=[r for r in base["rows"] if r["nfe"] is None]),data)
    print("PASS: analytic direction controls")
