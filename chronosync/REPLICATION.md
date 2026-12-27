# Replicating ChronoSync locally (FitzHugh–Nagumo first)

Paper: arXiv 2612.30031 (ICLR 2027). Only the 1D FHN and Burgers experiments are in this release.

## 1. What the code is

| Piece | File | Role |
|---|---|---|
| Conditional ERDM training | `chronosync/train.py` | Trains one rolling diffusion model per field: U\|V or V\|U. Config is the `cfg = TrainConfig(...)` block, no CLI. |
| ChronoSync sampler | `chronosync/inference.py` → `erdm_joint_rolling_sample_coupled` | Loads both models; inside every Heun step runs U then V (Lie–Trotter), relaxes estimates with κ, then rolls the window one frame. |
| Denoiser | `compositionalDiff/models/unetAttn_gated_causal_simple.py` | Space-time U-Net, downsamples X only, causal temporal attention, FiLM on noise level. |
| Noise schedule / loss | `compositionalDiff/diffusion/ddpm_latent.py` (`EDMRolling`), `train.py: erdm_loss_dataspace` | Per-frame noise rising across the window (rolling diffusion), EDM preconditioning. |
| Baselines | `baselines/*` | M2PDE(-AR), GenCP-AR (needs upstream GenCP repo), ERDM-Joint and FNO-AR-Joint (oracles, trained on coupled data). |

Input to the U\|V model: `[noisy U, prescribed V, U initial condition, per-frame noise level]` → denoised U.
At inference the "prescribed V" is replaced by V\|U's current estimate, and vice versa. That swap is the whole idea.

## 2. The big gap: no data

The repo ships no datasets and no generator. `data_gen/fhn.py` (added on this branch) rebuilds the FHN data from
Appendix E.1 / Table 3: Du=1e-3, Dv=5e-3, k=5e-3, α=β=1, x∈[-1,1] periodic, 128 points, 101 frames to t=2, RK4.

**Assumed, not in the paper:** the GRF kernel (squared-exponential), length scales and amplitudes, and linear
interpolation of the prescribed field inside each output interval. On 2026-12-27 they were re-tuned to two targets
the authors do publish: the field std their code lists for the conditional training data (README / `train.py`
comments) and the conditional-trajectory errors in Table 1. Settings now: length 0.4 in x, 0.2 in t, amplitude
U 0.6, V 0.5.

| check | paper | old settings | new settings |
|---|---|---|---|
| conditional data std U / V | 0.8455 / 0.4833 | 0.900 / 0.538 | 0.843 / 0.467 |
| conditional-trajectory rel. L2 U / V | 0.745 / 0.922 | 0.606 / 1.245 | 0.756 / 0.882 |

Models trained on the old data (`checkpoints/U`, `checkpoints/V`) do not match the new data. Regenerate before
replicating Table 1.

```bash
python data_gen/fhn.py --n 10000 --mode cond  --out FHN_dataset_uv_cond_train.pt
python data_gen/fhn.py --n 10000 --mode joint --out FHN_dataset_uv_joint_train.pt   # oracles only
python data_gen/fhn.py --n 50    --mode joint --out FHN_dataset_uv_joint_test.pt --seed 1
```
A 10k conditional file is about 3 GB (float32, 6 keys × 10000 × 101 × 128; a coupled file, 4 keys, about 2 GB). Keep them in `chronosync/data/` (git ignores `*.pt`); checkpoints go in `chronosync/checkpoints/` (also ignored).

`mu_o_other` / `sd_o_other` in `train.py` are never used: training computes its own statistics and stores them in the
checkpoint, which inference reads. Only `data_path`, `target_field`, `other_field` and `out_dir` need changing.

## 3. Paper vs. code differences to know about

* Paper App. G.1 says encoder blocks (4,4,4), mid 2, 4 heads; the shipped `train.py` cfg uses `blocks_per_stage=(2,2,4,6)`
  and the U-Net is built with `heads=8`. Use the shipped cfg first (it is what produced the checkpoints, most likely).
* `ModelCheckpoint` monitors `erdm/train_loss`; the "best" path printed at the end can be empty. Use `erdm/last.ckpt`.
* Training uses `DDPStrategy` and `bf16-mixed`; on a single consumer GPU without bf16 (pre-Ampere) switch to `16-mixed`.
* Windows: the training scripts used DDP with NCCL, which Windows lacks, and gloo fails with
  "unsupported gloo device" on many hosts. This branch runs them single-device (`strategy="auto"`) when
  `os.name == "nt"` (unchanged on Linux).
* Paper training budget: lr 1e-4, batch 32, cosine schedule, 1000 epochs (`erdm_max_epochs`). That is a lot on one GPU;
  start with 100–200 epochs to check the trend.

## 3b. GPU memory (8 GB laptop GPU)

Shipped cfg (c_base 128, blocks (2,2,4,6)): 245 M parameters. Weights + grads + AdamW + EMA in fp32 is about 4.9 GB
before activations; activations at batch 32, W=16 add roughly 1.4 GB (measured on CPU, bf16). Expect about 7 GB total:
borderline on 8 GB. Safe option with no change to the paper's effective batch: `batch_size=16, grad_accum_steps=2`.
The paper's App. G.1 architecture (blocks (4,4,4,2)) is 143 M parameters and would be lighter.

## 4. Order of work

1. Smoke test (minutes, CPU is fine): generate 64 cond + 8 joint, run `python data_gen/smoke_test.py`. Checks the
   whole train → load → coupled rollout path. Done in the cloud: it runs.
2. FHN replication: generate data, train U\|V and V\|U, run ChronoSync on the 50 test trajectories with W=16, 32 Heun steps,
   κ=0.25, n_boot_roll=1. Target (Table 1): rel. L2 U 0.009, V 0.005; conditional data 0.745 / 0.922.
3. One cheap baseline for reference: compute the "conditional trajectories" row (no training needed) and train FNO-AR-Joint.
4. Burgers (256×512, W=50) once FHN matches. Generator: `data_gen/burgers.py` (see section 6).
5. Your own method: compare on the same test file with the same metric (rel. L2 over all frames, and the
   conditional-to-oracle gap recovered, App. J.3).

## 5. Where your own ideas plug in

* Sampler only (no retraining): `_erdm_coupled_heun_reverse_chain` is the single place where fields are composed.
  Splitting order, κ schedules (`lambda_heun_min` already exists), how often to exchange estimates
  (`cross_update_start_frac`), more bootstrap passes.
* Model: swap the U-Net in `train.py` (it is wrapped by `EDMPrecondWrapper`, so any `net(x, cond, emb)` works).
* Training: the loss in `erdm_loss_dataspace`, e.g. conditioning noise (`conditioning_noise` flag exists but is unused).

## 6. Full-paper replication map (checked 2026-12-27)

### Equations and data

* **FHN** (App. E.1, Table 3): `data_gen/fhn.py` matches every listed value: equations 97–99, x∈[−1,1], 128 points,
  periodic, 101 frames to T=2, RK4, central-difference Laplacian, CFL 0.4. Only the GRF settings are assumed (above).
* **Burgers** (App. E.2, Table 4): `data_gen/burgers.py`. Equations 100–102, x∈[0,1], 256 points, periodic,
  dt=1e-4, 512 frames, ν=D=1e-2, β=1, λ=0, c_ref=0, conservative first-order upwind fluxes, central Laplacian, and the
  paper's update order (c first, then v with the new c). In the files U = v (velocity), V = c (concentration).
  Assumed GRF: length 0.075 in x, half the run in t, amplitude v 0.81, c 0.83. Checks: conditional data std
  U 0.736 / V 0.797 (paper's code: 0.7425 / 0.7948); conditional c error about 0.50 (Table 1: 0.504).
  Size: 0.52 MB per trajectory per tensor, so 10,000 conditional trajectories are about 21 GB and 10,000 coupled about
  10.5 GB. `chronosync/train.py` and `baselines/m2pde/trainm2pde.py` now open data with `mmap=True` (the others already
  did), so files bigger than the 15.6 GB of RAM load from disk.
* **Darcy and Rayleigh–Bénard**: not reproducible from this repository. The release has no code or configs for them;
  Darcy data needs the MOOSE finite-element solver (130 s per coupled trajectory, 4,800 trajectories), and
  Rayleigh–Bénard needs a Fourier–Chebyshev spectral solver (Dedalus-type, 102 s per trajectory, 4,329 trajectories).
  Their 2D models are also far beyond 8 GB of VRAM at the paper's settings.

### Paper result → what produces it

| Paper item | Produced by | Status |
|---|---|---|
| Table 1 FHN/Burgers, conditional row | `data_gen/conditional_reference.py` | ready (FHN). Burgers reuses it once adapted |
| Table 1 ChronoSync | `chronosync/train.py --field U/V [--case burgers]`, then `chronosync/evaluate.py` | ready |
| Table 1 ERDM-Joint | `baselines/erdm_joint/train.py` + `inference_ERDM2DJoint.py` | train ready; no eval script yet |
| Table 1 FNO-AR-Joint | `baselines/fno_ar_joint/` | **broken in the release**: `train.py` trains a non-autoregressive 2D FNO (ICs → whole trajectory, `n_train=500`), but `inference_FNOARJoint.py` loads an autoregressive FNO1D checkpoint (`model_type="fno_ar_joint"`, `ar_params` with F_hist, k_bundle, pushforward) written by a `train_2D_FNO_AR_joint.py` that is not in the release. A matching training script has to be written from App. D.3 / G.3 |
| Table 1 M2PDE, M2PDE-AR | `baselines/m2pde/trainm2pde.py`, `trainm2pdear.py` + inference modules | train ready; no eval script yet |
| Table 1 GenCP-AR | `baselines/gencp_ar/` | **incomplete in the release**: needs the upstream GenCP repo and `model/cnoFHNBurg.py` (the 1D CNO backbone), which is not included |
| Table 15 gap recovered | from Table 1 errors | needs FNO-AR-Joint |
| Fig. 5 (FHN) / Fig. 6 (Burgers) space-time plots | `chronosync/plot_fhn.py` (truth, conditional, ChronoSync rows) | FHN ready; baseline rows and Burgers to add |
| Fig. 7 rollout error vs time | `chronosync/plot_fhn.py` | FHN (a, b) ready; (c) Burgers to add |
| Figs. 17–19 FHN ablations (κ, W, n_boot) | `chronosync/evaluate.py --kappa / --n_boot_roll`; W needs retraining per W | κ and n_boot ready; W = 4, 8, 32 need 3 more model pairs |
| Figs. 2–4, 8–16, Tables 14, 16–19, App. L | Darcy / Rayleigh–Bénard | not reproducible (above) |

### Code vs. paper differences found

* FNO-AR-Joint training script missing (above).
* `baselines/fno_ar_joint/train.py` cfg uses `n_train=500`; the paper uses the same 10,000 as every method.
* ChronoSync U-Net: shipped cfg `blocks_per_stage=(2,2,4,6)`, 245 M params; paper G.1 says (4,4,4) + mid 2.
* GenCP-AR Burgers YAMLs use W=48; the paper's Table 12/13 say 50.
