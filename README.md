# Sources of Sampling Error in Flow Matching

I use a two-dimensional Gaussian mixture to separate numerical integration error, velocity regression error and sample quality. The experiments compare solvers, perturb an analytic field at fixed error magnitude, and test Reflow against a shuffled control. All samples are simulated. No dataset, GPU or pretrained weights are needed.

## Reproduce from scratch

Extract the archive to an empty folder. Run the commands below in Windows PowerShell from the folder containing this README. I used Python 3.12.16, CPU PyTorch 2.15.0+cpu, NumPy 2.5.5 and Matplotlib 3.11.2 on Windows 11. Installation requires access to the packages. Training, sampling and verification run offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r experiments/requirements.txt -c environment.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe experiments/e_flow_matching.py
.\.venv\Scripts\python.exe experiments/e_followup.py
.\.venv\Scripts\python.exe experiments/e_direction.py
.\.venv\Scripts\python.exe verify.py
```

Run the three stages in order. The first trains three teachers. The second evaluates the teachers and trains one shuffled and one matched student per seed. The third reads the newly computed teacher field MSE in `runs/E-followup/base/metrics.json` and runs the analytic controls. It needs no extra training. Each stage writes to `runs/`. A repeat run replaces the corresponding outputs. Use a fresh extraction to keep earlier results. The second script also accepts `--stage base` or `--stage reflow` for partial reruns.

The archive includes `environment.txt` and four reference JSON files. Only verification uses the reference files. In a source tree without the constraints file, omit `-c environment.txt`. Without a reference directory, the verifier runs internal checks only. Use `python verify.py --reference PATH` to select an independent directory laid out like `runs/`. Keep assertions enabled. Non-timing metrics use absolute tolerance 1e-6 and relative tolerance 1e-5 against the reference. Internal analytic identities use tighter tolerances. CPU libraries can affect training. Timings and environment fields are excluded from the reference comparison.

## Regenerate the data

For seeds s = 11, 23, 37, draw independent standard normal vectors Z and ε in two dimensions, an independent uniform label C in 0…7, and a uniform time t in [0,1]. Set μ(C) = 2(cos(πC/4), sin(πC/4)) and X = μ(C) + 0.25ε. Feed ((1−t)Z+tX, t) to a 3 → 96 → 96 → 2 MLP with SiLU hidden layers. Regress X−Z with mean squared error over both coordinates. Use Adam, learning rate 0.0015, and 4,500 batches of 384 pairs. Evaluate the last weights. The network never receives C.

| RNG seed | Use per training seed |
| --- | --- |
| s | Network initialization, reset for each model |
| s+100, s+200 | 1,728,000 online teacher pairs and 8,192 held-out pairs |
| s+300, s+400, s+500 | 2,048 shared starts, 2,048 common target samples and 2,048 independent draws |
| s+1500 | 4,096 fresh pairs reused at 21 times for the field diagnostic |
| s+1700 | 8,192 independent pairs to check the perturbation magnitude |
| s+2000, s+2500 | 65,536 training and 8,192 validation starts mapped through the frozen teacher with 32 RK4 steps |
| s+2100, s+2200, s+2300 | Source indices, independent endpoint indices for the shuffled control, and student training times |
| s+2400, s+2600 | Student validation times and the control's endpoint permutation |

The matched student keeps each source's teacher endpoint. The control samples endpoint indices independently with replacement during training. The students share the model, initialization, source indices, times, optimizer and training budget.

## Equal-magnitude controls

I compute the mixture score s_t = ∇ log p_t, and use J(x,y) = (−y,x). The four additions to the analytic velocity are ±α s_t and ±α J s_t. At the same position and time they have equal length. I set α to the square root of the ratio of two pooled validation means, the teacher's field MSE and mean squared score per coordinate. This gives α ≈ 0.100998. Only the mean squared magnitude is matched to the teacher.

I reuse the original float32 draws, then evaluate the analytic fields and RK4 in float64. The main comparison uses 128 steps. Recheck at 256 and 512 steps for the full perturbations and baseline. The half-amplitude groups use 128 steps. For an independent check I use seeds 1001–1012 with the same +300, +400 and +500 offsets, 4,096 starts per batch and 128 steps. Compute differences within a batch before averaging. The 95% intervals use a paired t statistic with 11 degrees of freedom. These batches measure sampling variation.

## Find the report results

| Folder under runs/ | Contents |
| --- | --- |
| `E/` | Teacher weights, loss history and Fig. 3 (`transport.png`) |
| `E-followup/base/` | Table 1, Figs. 1, 2 and 4, trajectory arrays, field errors, loss decomposition and an extra velocity plot |
| `E-direction/` | Table 2, Fig. 5 (`e_direction.png`), arrays, field checks, per-seed statistics, paired differences and refinement tests |
| `E-followup/reflow/` | Table 3, Fig. 6, student metrics, costs and six checkpoints |

Tables 1 and 3 use `rows` in their respective JSON files. Compute the mean and sample SD across seeds. Multiply `within_two_sigma` by 100 for percentages. The two tables use separate timings on one CPU thread. For each 2,048-point batch, discard one warm-up, take the median of five trials for Euler or Heun and three for RK4, then summarize across seeds. Wall times vary. The base trajectory arrays have shape (9, 2048, 2).

For Table 2, select `main` in `statistics.csv`. The baseline is `oracle`, the signs of `score` and `turn` denote the signed score and its rotation. Use `near`, `sliced_w1` and `mode_change`. Multiply rates by 100. The exploratory mode change counts starts whose nearest endpoint center differs from the analytic baseline. It does not measure changes in the eight mode frequencies. Field MSE is the across-seed mean of the calibration split in `field_checks.csv`. The negative signs are plotted in Fig. 5. Both signs are tabulated. The supplementary batches are under `extra`. The verifier recomputes endpoint metrics with NumPy and checks the continuity equation by automatic differentiation.

## Numerical checks

- At 32 network evaluations, Euler and Heun have endpoint RMSE 0.03696 and 0.00246 against the same teacher RK4 solution.
- At 128 RK4 steps the teacher and analytic near-center rates are 76.17% and 86.70%. The threshold is 0.5 from any center.
- At field MSE 0.04928, the positive and negative score perturbations give 98.91% and 50.68%. Rotating them gives 86.74% and 86.38%.
- At eight evaluations, teacher Heun gives 72.35% and Reflow Euler gives 72.61%. Compare sample quality to the original target and integration error to each model's own fine solution.

## Sources

The base experiment follows AIS6002 Recommendation 6, [Lipman et al.](https://arxiv.org/abs/2210.02747) and [Liu et al.](https://arxiv.org/abs/2209.03003). For the direction controls see [Huang et al.](https://proceedings.mlr.press/v267/huang25ag.html) on flow divergence, [Horvat and Pfister](https://arxiv.org/abs/2402.03845) on density-preserving perturbations, [Khelifa et al.](https://arxiv.org/abs/2606.06179) on equal-energy errors and [Hines, Eq. (5)](https://arxiv.org/pdf/2612.26990#page=3) on the rotated score. The report describes how I used OpenAI Codex and Google Gemini. I checked all references against the original papers.
