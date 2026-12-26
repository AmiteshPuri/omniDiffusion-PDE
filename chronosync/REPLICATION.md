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

**Assumed, not in the paper:** GRF kernel and length scales (0.2 in x, 0.4 in t), amplitudes (U 1.0, V 0.5),
linear interpolation of the prescribed field inside each output interval. Sanity check: the generated
conditional data gives U std ≈ 0.91, V std ≈ 0.55 vs. the paper's 0.85 / 0.48, so it is in the right regime but
not identical. Expect numbers near, not equal to, Table 1. Asking the authors for their generator would close this.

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
4. Burgers (256×512, W=50) once FHN matches. Its generator still has to be written (App. E.2, Table 4).
5. Your own method: compare on the same test file with the same metric (rel. L2 over all frames, and the
   conditional-to-oracle gap recovered, App. J.3).

## 5. Where your own ideas plug in

* Sampler only (no retraining): `_erdm_coupled_heun_reverse_chain` is the single place where fields are composed.
  Splitting order, κ schedules (`lambda_heun_min` already exists), how often to exchange estimates
  (`cross_update_start_frac`), more bootstrap passes.
* Model: swap the U-Net in `train.py` (it is wrapped by `EDMPrecondWrapper`, so any `net(x, cond, emb)` works).
* Training: the loss in `erdm_loss_dataspace`, e.g. conditioning noise (`conditioning_noise` flag exists but is unused).
