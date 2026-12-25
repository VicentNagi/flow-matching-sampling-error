"""Recommendation 6: budgets, oracle diagnostics, and one reflow iteration."""

import argparse
from time import perf_counter

import numpy as np
import torch

from common import COLORS, ROOT, SEEDS, generator, mlp, optimizer_step, output_dir, plt, save_figure, save_results
from e_flow_matching import BATCH, CENTERS, DIRECTIONS, N_EVAL, N_VAL, STEPS
from e_flow_matching import endpoint_rmse, integrate, mode_statistics, oracle, sliced_wasserstein, target, timed_solve, velocity_data

BUDGETS = (8, 16, 32, 64)
COMMON = np.linspace(0, 1, 9)
GRID_T = np.linspace(0, 1, 21)
BANK = 65536
TEACHER_STEPS = 32
REF_STEPS = 128
N_STRATA = 4096


def field_for(model):
    def field(points, time):
        return model(torch.cat((points, torch.full_like(points[:, :1], time)), dim=1))
    return field


def load_original(seed):
    model=mlp(3,2,width=96)
    model.load_state_dict(torch.load(ROOT/'runs'/'E'/f'velocity_{seed}.pt',map_location='cpu',weights_only=True))
    return model.eval()


# Subsample a full trajectory at k/8, k=0,...,8. No interpolation between solver steps.
def path(field, initial, steps, scheme):
    assert steps % 8 == 0
    _, trajectory=integrate(field,initial,steps,scheme,trace_n=len(initial))
    return trajectory[::steps//8]


# Chord RMSE penalizes nonuniform speed along a line. Detour compares total lengths.
# Both summaries use the same nine nodes for every model.
def straightness(trajectory):
    start,stop=trajectory[0],trajectory[-1]
    chord=stop-start
    linear=start[None]+COMMON[:,None,None]*chord[None]
    delta=trajectory-linear
    length=np.linalg.norm(np.diff(trajectory,axis=0),axis=-1).sum(axis=0)
    direct=np.linalg.norm(chord,axis=-1)
    assert length.sum()+1e-5>=direct.sum()
    return dict(chord_rmse=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1)))),
                detour=float(length.sum()/direct.sum()-1))


def row(seed,group,solver,points,true_sorted,reference=None,nfe=None,elapsed=None,trials=None):
    return dict(seed=seed,model=group,solver=solver,nfe=nfe,milliseconds=elapsed,timing_trials_ms=trials,
                endpoint_rmse=None if reference is None else endpoint_rmse(points,reference),
                sliced_w1=sliced_wasserstein(points,true_sorted),**mode_statistics(points))


# Use the original teacher evaluation streams to pair every comparison by seed and start.
def test_points(seed):
    z=torch.randn(N_EVAL,2,generator=generator(seed+300))
    samples=target(N_EVAL,generator(seed+400))
    return z,(samples@DIRECTIONS).sort(dim=0).values


def budget_figure(output, rows):
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.6),layout="constrained")
    for ax,key,ylabel in zip(axes,("endpoint_rmse","within_two_sigma"),("Paired endpoint RMSE","Fraction within two sigma")):
        for scheme,color in (("Euler",COLORS[1]),("Heun",COLORS[2])):
            vals=np.array([[r[key] for r in rows if r['solver']==scheme and r['nfe']==n] for n in BUDGETS])
            ax.errorbar(BUDGETS, vals.mean(1), yerr=vals.std(1,ddof=1), marker="o",color=color,capsize=2,label=scheme)
        ax.set(xscale="log",xticks=BUDGETS,xlabel="Network evaluations per sample",ylabel=ylabel)
        ax.set_xticks(BUDGETS, labels=[str(n) for n in BUDGETS])
        ax.minorticks_off()
    for scheme,c,ls,label in (("Analytic RK4",COLORS[3],"--","Analytic flow reference"),("Truth MC",COLORS[0],":","True-sample reference"),("RK4 128", "#77818c","-.","Learned RK4 limit")):
        axes[1].axhline(np.mean([r['within_two_sigma'] for r in rows if r['solver']==scheme]),c=c,ls=ls,lw=.9,label=label)
    for ax in axes: ax.legend(frameon=False,fontsize=7)
    save_figure(fig,output,"e2_budget")


def base_figures(output, rows, example, errors, time_mse, decompositions, vector_model):
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for key,label,style,color in (("rk4","RK4 128",":",COLORS[0]),("euler32","Euler 32","-",COLORS[2]),("euler8","Euler 8","--",COLORS[1])):
        val=example[key][:,:24]
        axes[0].plot(val[:,:,0],val[:,:,1],ls=style,color=color,alpha=.86,lw=1.18)
        axes[0].plot([],[],ls=style,color=color,lw=1.3,label=label)
    axes[0].scatter(*example['rk4'][0,:24].T,marker="o",s=12,c="black",label="Shared starts",zorder=4)
    axes[0].set(xlabel="Coordinate 1",ylabel="Coordinate 2",aspect="equal",title="24 paired paths, seed 11")
    axes[0].legend(frameon=False,fontsize=8,loc="upper right")
    for key,label,c in (("euler8","Euler 8",COLORS[1]),("euler32","Euler 32",COLORS[2])):
        ys=np.array([r[key] for r in errors])
        axes[1].plot(COMMON,ys.mean(0),"-o",ms=3.5,color=c,label=label)
        axes[1].fill_between(COMMON,ys.min(0),ys.max(0),color=c,alpha=.20)
    axes[1].set(xlabel="Time",ylabel="Paired RMSE vs RK4 128",title="2,048 matched paths per seed")
    axes[1].legend(frameon=False)
    save_figure(fig,output,"e1_trajectory")

    budget_figure(output, rows)

    fig,axes=plt.subplots(1,2,figsize=(9.5,3.5),layout="constrained")
    terms=("pair_mse","oracle_pair_mse","field_mse","cross_term")
    labels=("Pair MSE","Oracle residual","Field MSE","Cross term")
    vals=np.array([[r[k] for k in terms] for r in decompositions])
    bars=axes[0].bar(labels,vals.mean(0),yerr=vals.std(0,ddof=1),color=COLORS,capsize=2)
    axes[0].bar_label(bars,labels=[f"{x:.4f}" for x in vals.mean(0)],padding=3, fontsize=8)
    axes[0].set_ylim(-.15,2.37)
    axes[0].set_ylabel("Mean squared error per coordinate")
    axes[0].tick_params(axis="x",labelrotation=12)
    ys=np.asarray(time_mse)
    axes[1].plot(GRID_T,ys.mean(0),"-o",ms=3,color=COLORS[2])
    axes[1].fill_between(GRID_T,ys.min(0),ys.max(0),color=COLORS[2],alpha=.2)
    axes[1].set(xlabel="Time",ylabel="Squared field error per coordinate",title="Analytic reference by time")
    save_figure(fig,output,"e3_error")

    axis=torch.linspace(-3,3,17)
    points=torch.cartesian_prod(axis,axis)
    fig,axes=plt.subplots(2,3,figsize=(9.3,6.2),layout="constrained")
    for j,t in enumerate((.25,.50,.75)):
        for i,(method,field) in enumerate((("Analytic",oracle),("Learned",vector_model))):
            v=field(points,t).numpy()
            ax=axes[i,j]
            ax.quiver(*points.numpy().T,*v.T,np.linalg.norm(v,axis=1),cmap="viridis",clim=(0,6),scale=46,width=.004)
            ax.scatter(*(t*CENTERS).T,s=5,c="#c76535")
            ax.set(title=f"{method}, t={t:.2f}",xlim=(-3.25,3.25),ylim=(-3.25,3.25),aspect="equal")
    save_figure(fig,output,"e4_velocity")


def original_analysis():
    output=output_dir("E-followup/base")
    rows,paths,errors,time_mse,decompositions=[],{},[],[],[]
    refinement={}
    # Sanity check: Heun integrates the time-only velocity v(t)=t exactly on [0,1].
    check,_=integrate(lambda points,t:torch.full_like(points,t),torch.zeros(2,2),4,"heun")
    assert torch.equal(check,torch.full_like(check,.5))
    with torch.inference_mode():
        for seed in SEEDS:
            model=load_original(seed)
            field=field_for(model)
            z,true_sorted=test_points(seed)
            rk,rk_ms,rk_trials=timed_solve(field,z,REF_STEPS,"rk4",3)
            fine,_=integrate(field,z,2*REF_STEPS,"rk4")
            refinement[str(seed)]=endpoint_rmse(rk,fine)
            assert refinement[str(seed)]<1e-4
            analytic,_=integrate(oracle,z,REF_STEPS,"rk4")
            true=target(N_EVAL,generator(seed+500))
            rows.extend((row(seed,"reference","Truth MC",true,true_sorted),row(seed,"reference","Analytic RK4",analytic,true_sorted),
                         row(seed,"independent","RK4 128",rk,true_sorted,rk,4*REF_STEPS,rk_ms,rk_trials)))
            # Hold NFE fixed, so a Heun run takes half as many steps as an Euler run.
            for n in BUDGETS:
                for solver,cost in (("euler",1),("heun",2)):
                    value,ms,trials=timed_solve(field,z,n//cost,solver,5)
                    rows.append(row(seed,"independent",solver.title(),value,true_sorted,rk,n,ms,trials))
            paths[seed]={"euler8":path(field,z,8,"euler"),"euler32":path(field,z,32,"euler"),"rk4":path(field,z,REF_STEPS,"rk4")}
            if seed==SEEDS[0]:
                detailed={label:integrate(field,z[:24],steps,scheme,trace_n=24)[1]
                          for label,steps,scheme in (("euler8",8,"euler"),("euler32",32,"euler"),("rk4",REF_STEPS,"rk4"))}
            for label in paths[seed]: assert np.array_equal(paths[seed][label][0],z.numpy())
            err={k:np.sqrt(np.mean(np.sum((p-paths[seed]["rk4"])**2,axis=-1),axis=1)).tolist()
                 for k,p in paths[seed].items() if k!="rk4"}
            errors.append(dict(seed=seed,**err))
            # Match the held-out pairs from teacher training. Expand squared error in float64.
            # The cross term vanishes in expectation but is generally nonzero on this sample.
            points,t,v=velocity_data(N_VAL,generator(seed+200))
            estimate=model(torch.cat((points,t),dim=1)).double()
            best=oracle(points,t).double()
            residual=v.double()-best
            error=estimate-best
            terms=dict(seed=seed,pair_mse=float((estimate-v).square().mean()),oracle_pair_mse=float(residual.square().mean()),
                       field_mse=float(error.square().mean()),cross_term=float(-2*(error*residual).mean()))
            assert abs(terms['pair_mse']-sum(terms[k] for k in ('oracle_pair_mse','field_mse','cross_term')))<1e-10
            # Draw 4,096 fresh endpoint pairs once per seed and reuse them at all 21 times.
            # These states follow the prescribed interpolation marginals, not model trajectories.
            rng=generator(seed+1500)
            source=torch.randn(N_STRATA,2,generator=rng)
            dest=target(N_STRATA,rng)
            values=[]
            for instant in GRID_T:
                u=(1-instant)*source+instant*dest
                values.append(float((field(u,instant)-oracle(u,instant)).square().mean()))
            decompositions.append(terms)
            time_mse.append(values)
            print(f"E base seed={seed} field MSE={terms['field_mse']:.5f}",flush=True)
        base_figures(output,rows,detailed,errors,time_mse,decompositions,field_for(load_original(SEEDS[0])))
    np.savez_compressed(output/'trajectories.npz',time=COMMON,**{f'{seed}_{k}':p for seed,entries in paths.items() for k,p in entries.items()})
    save_results(output,dict(n=N_EVAL,validation_pairs=N_VAL,budgets=BUDGETS,common_time=COMMON.tolist(),time_grid=GRID_T.tolist(),
                             stratum_samples=N_STRATA,reference_steps=REF_STEPS,timing_repeats=5),
                 rows,trajectory_errors=errors,decomposition=decompositions,time_mse=time_mse,refinement=refinement)


# Batch generation bounds memory while keeping endpoint order fixed.
def endpoint_bank(field, z, steps):
    with torch.inference_mode():
        return torch.cat([integrate(field,part,steps,"rk4")[0] for part in z.split(2048)])


# Reseed both students identically. Independent RNGs prevent shuffling from altering
# initial weights, source indices or interpolation times.
def train_reflow(seed,z,x,val_src,val_dst,shuffled):
    torch.manual_seed(seed)
    model=mlp(3,2,width=96)
    opt=torch.optim.Adam(model.parameters(),lr=.0015)
    indices,misalign,times=(generator(seed+k) for k in (2100,2200,2300))
    start=perf_counter()
    for step in range(1,STEPS+1):
        i=torch.randint(len(z),(BATCH,),generator=indices)
        # Matched pairs retain the teacher map. The control resamples target indices with replacement.
        j=torch.randint(len(x),(BATCH,),generator=misalign) if shuffled else i
        a,b=z[i],x[j]
        t=torch.rand(BATCH,1,generator=times)
        v=model(torch.cat(((1-t)*a+t*b,t),1))
        optimizer_step(opt,(v-(b-a)).square().mean())
    elapsed=perf_counter()-start
    with torch.inference_mode():
        t=torch.rand(len(val_src),1,generator=generator(seed+2400))
        target_v=val_dst-val_src
        estimate=model(torch.cat(((1-t)*val_src+t*val_dst,t),1))
        risk=float((estimate-target_v).square().mean())
    return model.eval(),elapsed,risk


def reflow_analysis():
    output=output_dir("E-followup/reflow")
    rows,diagnostics,example=[],[],{}
    for seed in SEEDS:
        original=load_original(seed)
        field=field_for(original)
        src=torch.randn(BANK,2,generator=generator(seed+2000))
        val_src=torch.randn(N_VAL,2,generator=generator(seed+2500))
        start=perf_counter()
        dst=endpoint_bank(field,src,TEACHER_STEPS)
        val_dst=endpoint_bank(field,val_src,TEACHER_STEPS)
        teacher_seconds=perf_counter()-start
        # Verify the 32-step bank approximation against 128 steps on held-out starts.
        check=endpoint_rmse(val_dst[:N_EVAL],endpoint_bank(field,val_src[:N_EVAL],REF_STEPS))
        assert check<1e-4
        # Materialize regular tensors for use as gradient inputs.
        dst=dst.clone(); val_dst=val_dst.clone()
        # Validation shuffles by permutation so the control sees exactly the same endpoint multiset.
        permutation=torch.randperm(len(val_dst),generator=generator(seed+2600))
        models={"Independent teacher":original}
        for group,shuffled in (("Reflow",False),("Shuffled teacher pairs",True)):
            model,seconds,risk=train_reflow(seed,src,dst,val_src,val_dst[permutation] if shuffled else val_dst,shuffled)
            models[group]=model
            torch.save(model.state_dict(),output/f'{"shuffle" if shuffled else "reflow"}_{seed}.pt')
            diagnostics.append(dict(seed=seed,model=group,validation_pair_mse=risk,train_seconds=seconds,
                                    teacher_seconds=teacher_seconds,teacher_refinement_rmse=check))
            print(f"E reflow seed={seed} {group}: pair MSE={risk:.5f}, training={seconds:.2f}s",flush=True)
        z,truth=test_points(seed)
        with torch.inference_mode():
            for group,model in models.items():
                learned=field_for(model)
                # Each model has its own numerical reference, but all share the true target for quality.
                rk,ms,trials=timed_solve(learned,z,REF_STEPS,"rk4",3)
                trace=path(learned,z,REF_STEPS,"rk4")
                rows.append(dict(**row(seed,group,"RK4 128",rk,truth,rk,4*REF_STEPS,ms,trials),**straightness(trace)))
                for n in (8,32):
                    end,ms,trials=timed_solve(learned,z,n,"euler",5)
                    rows.append(row(seed,group,"Euler",end,truth,rk,n,ms,trials))
                if seed==SEEDS[0]: example[group]=trace[:,:24]
    fig,axes=plt.subplots(1,3,figsize=(9.7,3.45),layout="constrained",sharex=True,sharey=True)
    for ax,group,clr in zip(axes,("Independent teacher","Shuffled teacher pairs","Reflow"),COLORS):
        trace=example[group]
        ax.plot(trace[:,:,0],trace[:,:,1],color=clr,alpha=.84,lw=1.22)
        ax.scatter(*trace[0].T,s=11,c="black",label="Start",zorder=4)
        ax.scatter(*trace[-1].T,s=13,c="#bd643f",label="End",zorder=4)
        ax.set(title=group,aspect="equal",xlim=(-3.5,3.5),ylim=(-3.5,3.5),xlabel="Coordinate 1")
    axes[0].set_ylabel("Coordinate 2")
    axes[2].legend(frameon=False,fontsize=7)
    save_figure(fig,output,"e5_reflow_paths")
    save_results(output,dict(train_steps=STEPS,batch=BATCH,teacher_bank=BANK,teacher_steps=TEACHER_STEPS,
                             teacher_method="RK4",heldout_pairs=N_VAL,ref_steps=REF_STEPS),rows,diagnostics=diagnostics)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("base","reflow","all"),default="all")
    stage=parser.parse_args().stage
    if stage in ("base","all"): original_analysis()
    if stage in ("reflow","all"): reflow_analysis()
