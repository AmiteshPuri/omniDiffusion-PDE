# Replicating the ChronoSync paper locally (FHN and Burgers)

Paper: arXiv 2612.30031 (ICLR 2027). This release has code for the 1D FitzHugh–Nagumo (FHN) and viscous Burgers
experiments only. **The authors' files are kept exactly as released**: everything added for this PC is in new files
(listed in section 2). Section 7 is the ordered list of commands to run.

## 1. What the authors' code is

| Piece | File | Role |
|---|---|---|
| Conditional ERDM training | `chronosync/train.py` | One rolling diffusion model per field: U\|V or V\|U. Configured by its `cfg = TrainConfig(...)` block. |
| ChronoSync sampler | `chronosync/inference.py` → `erdm_joint_rolling_sample_coupled` | Inside every Heun step runs U then V (Lie–Trotter), relaxes estimates with κ, rolls the window one frame. |
| Denoiser | `compositionalDiff/models/unetAttn_gated_causal_simple.py` | Space-time U-Net, downsamples X only, causal temporal attention, FiLM on the noise level. |
| Noise schedule / loss | `compositionalDiff/diffusion/ddpm_latent.py` (`EDMRolling`), `train.py: erdm_loss_dataspace` | Per-frame noise rising across the window, EDM preconditioning. |
| Baselines | `baselines/*` | M2PDE, M2PDE-AR, GenCP-AR (decoupled data); ERDM-Joint, FNO-AR-Joint (oracles on coupled data). |

Input to the U\|V model: `[noisy U, prescribed V, U initial condition, per-frame noise level]` → denoised U. At
inference the "prescribed V" is replaced by V\|U's current estimate, and vice versa.

## 2. Files added for this replication (none of the authors' files is edited)

| File | What it does |
|---|---|
| `data_gen/fhn.py`, `data_gen/burgers.py` | Dataset generators (paper App. E.1 / E.2) in the exact format the loaders read |
| `data_gen/conditional_reference.py` | "Conditional trajectories" row of Table 1 (a PDE solve, no model) |
| `data_gen/check_data.py` | Reads the six data files and checks keys, shapes, N, and that the stored trajectories satisfy the paper's equations (with controls) |
| `data_gen/smoke_test.py` | Tiny 2-epoch train → load → coupled rollout check of the pipeline |
| `run_train.py` | Runs the authors' training scripts unchanged with this PC's paths and batch split (see below) |
| `resume.py` | Lets a stopped training run or evaluation continue where it stopped (used by `run_train.py`, `train_ar.py` and the two evaluate scripts; see section 7) |
| `baselines/fno_ar_joint/train_ar.py` | FNO-AR-Joint training; the released `train.py` cannot produce what the released inference loads |
| `chronosync/evaluate.py` | ChronoSync on the coupled test set, paper sampler settings |
| `baselines/evaluate_baseline.py` | ERDM-Joint, FNO-AR-Joint, M2PDE, M2PDE-AR on the same test set, same metric |
| `chronosync/table1.py` | Prints your Table 1 and Table 15 next to the paper's numbers |
| `chronosync/plot_paper.py` | Figs. 5, 6 (space-time maps), Fig. 7 (error vs PDE time), and an animation |
| `chronosync/plot_ablation.py` | Figs. 17–19 (κ, W, n_boot sensitivity) |

`run_train.py` imports a training script, copies its `cfg` with `dataclasses.replace` (data path, window W, output
folder, batch × accumulation = 32, the paper's effective batch), and patches a few library calls in that one process:
DDP → single device on Windows (no NCCL there, and gloo fails on many hosts); checkpoints every 25 epochs (an ERDM
checkpoint is about 4 GB); a final `last.ckpt` after training; `.pt` data opened with `mmap=True`. It also
starts the run from its newest checkpoint, so a stopped run continues (section 7).
Checkpoints go to `checkpoints/<method>/<case>[/<field>]`, results to `results/`, figures to `results/figures/<case>/`.

## 3. Data: equations checked against the paper

The release ships no datasets and no generator.

* **FHN** (App. E.1, Table 3): `data_gen/fhn.py` matches every listed value: equations 97–99, Du=1e-3, Dv=5e-3,
  k=5e-3, α=β=1, x∈[−1,1] periodic, 128 points, 101 frames to T=2, RK4, central-difference Laplacian, CFL 0.4.
* **Burgers** (App. E.2, Table 4): `data_gen/burgers.py`: equations 100–102, x∈[0,1] periodic, 256 points, dt=1e-4,
  512 frames, ν=D=1e-2, β=1, λ=0, c_ref=0, conservative first-order upwind fluxes, central Laplacian, and the paper's
  update order (c first, then v with the new c). In the files U = v (velocity), V = c (concentration).
* **Not in the paper (assumed):** the random-field (GRF) kernel, length scales and amplitudes. They were tuned to the
  two targets the authors do publish: the field std their code lists for the conditional training data (README and
  `train.py` comments), and the conditional-trajectory errors of Table 1.

| check | paper | ours |
|---|---|---|
| FHN conditional data std U / V | 0.8455 / 0.4833 | 0.843 / 0.467 |
| FHN conditional-trajectory rel. L2 U / V | 0.745 / 0.922 | 0.756 / 0.882 |
| Burgers conditional data std U / V | 0.7425 / 0.7948 | 0.736 / 0.800 |
| Burgers conditional-trajectory rel. L2 c | 0.504 | 0.503 |

Sizes chosen (2026-12-27): 1,000 training trajectories per file (paper: 10,000) and 50 test trajectories, in
`data/`. Earlier FHN data made with other GRF settings is kept in `data/old_grf/`; models and results made from it
(`checkpoints/U`, `checkpoints/V`, `results/old_grf/`) do not match the new test file.

* **Darcy and Rayleigh–Bénard**: not reproducible from this repository. The release has no code or configs for
  them; Darcy data needs the MOOSE finite-element solver (130 s per coupled trajectory, 4,800 trajectories),
  Rayleigh–Bénard a Fourier–Chebyshev spectral solver (102 s per trajectory, 4,329 trajectories), and their 2D models
  are far beyond 8 GB of VRAM at the paper's settings.

## 4. Paper vs. released code

* **FNO-AR-Joint**: the released `baselines/fno_ar_joint/train.py` trains a non-autoregressive 2D FNO (initial
  condition → whole trajectory, `n_train=500`). `inference_FNOARJoint.py` loads an autoregressive FNO1D checkpoint
  (`model_type="fno_ar_joint"`, `ar_params`) written by a `train_2D_FNO_AR_joint.py` that is not in the release.
  `train_ar.py` is written from App. D.3 / G.3 and Table 12 to produce exactly that checkpoint.
* **GenCP-AR**: needs the upstream GenCP repository and `model/cnoFHNBurg.py` (its 1D CNO backbone), which the
  release does not include. Not runnable as shipped; its Burgers YAMLs also use W=48 where the paper says 50.
* ChronoSync U-Net: shipped cfg `blocks_per_stage=(2,2,4,6)`, 245 M parameters, `heads=8`; App. G.1 says (4,4,4) +
  mid 2 and 4 heads. The shipped cfg is used.
* `mu_o_other` / `sd_o_other` in `train.py` are never used: training computes its own statistics.
* Training epochs: ChronoSync 1000 (`erdm_max_epochs`), ERDM-Joint 500, M2PDE 1500, M2PDE-AR 500 are the scripts'
  own defaults; FNO-AR-Joint 1000 (not given in the paper).

## 5. GPU memory (8 GB laptop GPU)

The ChronoSync model is 245 M parameters: weights + grads + AdamW + EMA is about 4.9 GB before activations, so
batches are split. FHN: 16 × 2 accumulation (measured fine). Burgers (W=50 on 256 points): 2 × 16; M2PDE takes whole
trajectories, so FHN 4 × 8 and Burgers 1 × 32. The Burgers and M2PDE settings are estimates: watch the first epoch.

ERDM-Joint's network (the authors' script) is 143 M parameters but runs at full spatial resolution (patch size 1;
ChronoSync patches x by 4), so at 16 × 2 it needed about 9 GB on FHN (measured: 7.6 GB on the card plus 1.3 GB that
Windows lent from system RAM) and took 4 minutes per epoch. Train it with `--micro_batch 8` (8 × 4, still a batch of
32; the network uses GroupNorm, so the split does not change what it learns). Windows does not fail when memory runs
out, it only slows down, so `run_train.py` now prints a memory check after two optimizer steps. When it says TOO FULL,
stop and start again with half the `--micro_batch`.

## 6. Paper result → what produces it

| Paper item | Produced by |
|---|---|
| Table 1, conditional row | `data_gen/conditional_reference.py --case fhn / burgers` |
| Table 1, ChronoSync | `run_train.py chronosync` (U and V), then `chronosync/evaluate.py` |
| Table 1, ERDM-Joint | `run_train.py erdm_joint`, then `baselines/evaluate_baseline.py --method erdm_joint` |
| Table 1, FNO-AR-Joint | `baselines/fno_ar_joint/train_ar.py`, then `evaluate_baseline.py --method fno_ar_joint` |
| Table 1, M2PDE / M2PDE-AR | `run_train.py m2pde / m2pde_ar` (U and V), then `evaluate_baseline.py --method m2pde / m2pde_ar` |
| Table 1, GenCP-AR | not runnable as released (section 4) |
| Table 1 and Table 15 printed | `chronosync/table1.py` |
| Figs. 5, 6, 7 | `chronosync/plot_paper.py --case fhn / burgers` |
| Figs. 17–19 | `chronosync/evaluate.py --kappa / --n_boot_roll / --W`, then `chronosync/plot_ablation.py` |
| Figs. 1–4, 8–16, Tables 14, 16–19, App. L | Darcy / Rayleigh–Bénard: not reproducible (section 3) |

## 7. Run list (from `chronosync\`, `pinns` env active)

Every command runs from the `chronosync` folder; no `PYTHONPATH` is needed. Quick checks (`--n 2`) write to
`results/ablation/` and never overwrite a full result.

**Stopping and continuing.** Every training command below, and both evaluate scripts, continue where they stopped
when you run the same command again (`resume.py`).
- To stop training, press Ctrl+C once. The current epoch finishes, the run saves `resume-epochNNNN.ckpt` next to
  `last.ckpt`, prints `saved ... Run the same command again to continue`, and exits. A second Ctrl+C stops at once,
  without that save.
- If the PC shuts down or the terminal closes, nothing more is needed: training also saves `resume-epochNNNN.ckpt`
  every 15 minutes (at the end of an epoch, replacing the previous one), so at most about 15 minutes of work are
  lost. The file is as big as `last.ckpt` (about 4 GB for ChronoSync); if OneDrive syncs this folder, pause it while
  training. It is deleted when the run finishes.
- The run starts from the checkpoint with the most training steps in its folder (`checkpoints/<method>/<case>[/<field>]`),
  whatever the file is called, and prints which one. A run stopped at an epoch end continues exactly as if it had
  never stopped: same weights, EMA, optimizer state and random numbers (checked on small models). A run started
  before this change continues from the last checkpoint the authors' script wrote (for the ERDM-Joint FHN run,
  epoch 399).
- Keep the same command. If you leave out `--micro_batch`, the run uses the split it was started with (checkpoints
  written from now on record it). A different `--epochs` changes the learning-rate schedule from that point, and
  the run says so.
- A finished run prints `already finished` and does nothing. To train it again from epoch 0, add `--fresh`: the old
  folder is renamed `<folder>_old_<date-time>`, nothing is deleted.
- An evaluation keeps its finished trajectories in `<result file>.partial` (after a batch of 5, at most once a
  minute) and continues after the last saved batch. The partial file is used only if the settings, the model files
  and the test file are unchanged, and it is removed once the result is saved.
- Data generation, tables and figures take minutes; they simply run again.

**0. Data and pipeline check (minutes).** The first line only reads the data files.
```
python data_gen/check_data.py
python data_gen/fhn.py --n 64 --mode cond --out smoke/FHN_cond.pt
python data_gen/fhn.py --n 8 --mode joint --out smoke/FHN_joint_test.pt --seed 1
python data_gen/smoke_test.py
```

**1. FHN training** (ChronoSync took about 4.5 h per model on this PC; for the others, read the speed off the first
epoch):
```
python run_train.py chronosync --case fhn --field U
python run_train.py chronosync --case fhn --field V
python -m baselines.fno_ar_joint.train_ar --case fhn
python run_train.py erdm_joint --case fhn --micro_batch 8
python run_train.py m2pde_ar --case fhn --field U
python run_train.py m2pde_ar --case fhn --field V
python run_train.py m2pde --case fhn --field U
python run_train.py m2pde --case fhn --field V
```

**2. FHN results** (ChronoSync and ERDM-Joint take hours on 50 trajectories; time them with `--n 2` first):
```
python data_gen/conditional_reference.py --case fhn
python -m chronosync.evaluate --case fhn
python -m baselines.evaluate_baseline --method fno_ar_joint --case fhn
python -m baselines.evaluate_baseline --method erdm_joint --case fhn
python -m baselines.evaluate_baseline --method m2pde_ar --case fhn
python -m baselines.evaluate_baseline --method m2pde --case fhn
python -m chronosync.table1 --case fhn
python -m chronosync.plot_paper --case fhn
```

**3. FHN ablations, Figs. 17–19** (κ and n_boot reuse the step-1 models; each W needs its own pair of models):
```
python -m chronosync.evaluate --case fhn --kappa 0.675
python -m chronosync.evaluate --case fhn --kappa 1.0
python -m chronosync.evaluate --case fhn --n_boot_roll 0
python -m chronosync.evaluate --case fhn --n_boot_roll 2
python run_train.py chronosync --case fhn --field U --W 8      (and --field V; same for W 4 and 32)
python -m chronosync.evaluate --case fhn --W 8
python -m chronosync.plot_ablation
```

**4. Burgers** (same steps with `--case burgers`; each sample is 512 × 256 instead of 101 × 128, so expect many times
longer, and time every evaluation with `--n 2` first):
```
python run_train.py chronosync --case burgers --field U
python run_train.py chronosync --case burgers --field V
python -m baselines.fno_ar_joint.train_ar --case burgers
python run_train.py erdm_joint --case burgers
python run_train.py m2pde_ar --case burgers --field U
python run_train.py m2pde_ar --case burgers --field V
python run_train.py m2pde --case burgers --field U
python run_train.py m2pde --case burgers --field V
python data_gen/conditional_reference.py --case burgers
python -m chronosync.evaluate --case burgers
python -m baselines.evaluate_baseline --method fno_ar_joint --case burgers
python -m baselines.evaluate_baseline --method erdm_joint --case burgers
python -m baselines.evaluate_baseline --method m2pde_ar --case burgers
python -m baselines.evaluate_baseline --method m2pde --case burgers
python -m chronosync.table1 --case burgers
python -m chronosync.plot_paper --case burgers
```

## 8. Where your own ideas plug in (after replication)

* Sampler only (no retraining): `_erdm_coupled_heun_reverse_chain` in `chronosync/inference.py` is the one place where
  fields are composed: splitting order, κ schedules (`lambda_heun_min`), exchange frequency (`cross_update_start_frac`),
  bootstrap passes.
* Model: the U-Net is wrapped by `EDMPrecondWrapper`, so any `net(x, cond, emb)` works.
* Training: `erdm_loss_dataspace`, e.g. conditioning noise (the `conditioning_noise` flag exists but is unused).
