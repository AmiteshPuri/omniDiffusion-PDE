"""Evaluate ChronoSync (U|V + V|U composition) on coupled FHN or Burgers test trajectories.

Paper settings (Table 13): W=16 (FHN) / 50 (Burgers), 32 Heun steps, Lie splitting, kappa=0.25, n_boot_roll=1.
Context: the first W true frames seed the rolling window (paper App. H.2 / Table 13: "provided initial
context W"; same as the README example).
Metric: relative L2 per field. The headline number is one norm over all test trajectories and all frames,
as in the README example; Table 16 says "over all 300 frames", i.e. context frames included. The paper does
not say whether it averages per trajectory, so the per-trajectory mean and the rolled-out-frames-only
error (frames >= W) are printed too.

Run from chronosync/ with PYTHONPATH set to it. Checkpoints default to where run_train.py writes them:
    python -m chronosync.evaluate --case fhn
    python -m chronosync.evaluate --case fhn --n 2 --n_steps 8      # quick check
    python -m chronosync.evaluate --case burgers --n 2              # time it before the full run
    python -m chronosync.evaluate --case fhn --kappa 0.675          # Fig. 17 point, saved under results/ablation/
A stopped evaluation continues after its last finished batch when the same command runs again (<output>.partial).
"""

import argparse
import os
import time

import torch

from chronosync.inference import erdm_joint_rolling_sample_coupled, load_erdm_dataspace
from resume import PartialResults


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["fhn", "burgers"], default="fhn")
    ap.add_argument("--ckpt_u", default=None, help="default checkpoints/chronosync/<case>/U/erdm/last.ckpt")
    ap.add_argument("--ckpt_v", default=None, help="default checkpoints/chronosync/<case>/V/erdm/last.ckpt")
    ap.add_argument("--test", default=None, help="default data/<case test file>")
    ap.add_argument("--out", default=None, help="default results/chronosync_<case>.pt")
    ap.add_argument("--n", type=int, default=None, help="number of test trajectories (default: all)")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--W", type=int, default=None, help="default 16 (FHN) / 50 (Burgers)")
    ap.add_argument("--n_steps", type=int, default=32)
    ap.add_argument("--kappa", type=float, default=0.25)
    ap.add_argument("--n_boot_roll", type=int, default=1)
    ap.add_argument("--splitting", default="lie", choices=["lie", "jacobi", "strang"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    test_file = {"fhn": "data/FHN_dataset_uv_joint_test.pt", "burgers": "data/burger_dataset_uv_joint_test.pt"}
    W_paper = 16 if args.case == "fhn" else 50
    args.W = args.W or W_paper
    # A non-default W uses the models run_train.py --W trained (Fig. 18); other changes reuse the paper models.
    tag = args.case if args.W == W_paper else f"{args.case}_W{args.W}"
    args.ckpt_u = args.ckpt_u or f"checkpoints/chronosync/{tag}/U/erdm/last.ckpt"
    args.ckpt_v = args.ckpt_v or f"checkpoints/chronosync/{tag}/V/erdm/last.ckpt"
    args.test = args.test or test_file[args.case]
    # Ablation runs (Figs. 17-19) go to results/ablation/<case>_<setting>.pt; the paper setting to chronosync_<case>.pt.
    changed = [f"kappa{args.kappa:g}"] * (args.kappa != 0.25) + [f"W{args.W}"] * (args.W != W_paper) \
        + [f"nboot{args.n_boot_roll}"] * (args.n_boot_roll != 1) + [f"steps{args.n_steps}"] * (args.n_steps != 32) \
        + [f"n{args.n}"] * (args.n is not None)  # quick checks on a few trajectories never overwrite the full result
    default_out = (f"results/ablation/{args.case}_{'_'.join(changed)}.pt" if changed
                   else f"results/chronosync_{args.case}.pt")
    args.out = args.out or default_out

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bu = load_erdm_dataspace(args.ckpt_u, device)
    bv = load_erdm_dataspace(args.ckpt_v, device)

    d = torch.load(args.test, map_location="cpu")
    N = d["U"].shape[0] if args.n is None else min(args.n, d["U"].shape[0])
    U, V = d["U"][:N, None].float(), d["V"][:N, None].float()          # [N,1,T,X]
    iu, iv = d["initU"][:N, None].float(), d["initV"][:N, None].float()
    T, n_cln, W = U.shape[2], 1, args.W

    part = PartialResults(args.out, args, [args.test, args.ckpt_u, args.ckpt_v])
    start, preds_u, preds_v = part.load()
    t0 = time.time()
    for s in range(start, N, args.batch):
        e = min(s + args.batch, N)
        up, vp = erdm_joint_rolling_sample_coupled(
            bu, bv,
            init_u_full=iu[s:e], init_v_full=iv[s:e],
            x0_init_u=(U[s:e, :, :W] - bu.mu_o.cpu()) / bu.sd_o.cpu(),
            x0_init_v=(V[s:e, :, :W] - bv.mu_o.cpu()) / bv.sd_o.cpu(),
            roll_steps=W, n_cln=n_cln, num_frames=T - n_cln,
            N_steps=args.n_steps, splitting_mode=args.splitting,
            lambda_heun=args.kappa, n_boot_roll=args.n_boot_roll, verbose=False,
        )
        preds_u.append(up.cpu())
        preds_v.append(vp.cpu())
        part.save(e, preds_u, preds_v)
        print(f"trajectories {e}/{N}  ({time.time() - t0:.0f} s)", flush=True)

    up, vp = torch.cat(preds_u), torch.cat(preds_v)
    def rel(p, t):
        return (torch.linalg.norm(p - t) / torch.linalg.norm(t)).item()

    def rel_per_traj(p, t):
        return (torch.linalg.norm((p - t).flatten(1), dim=1) / torch.linalg.norm(t.flatten(1), dim=1)).mean().item()

    rel_u, rel_v = rel(up, U), rel(vp, V)
    paper = "U 0.009, V 0.005" if args.case == "fhn" else "c (V) 0.025"
    print(f"ChronoSync ({args.case}) relative L2  U: {rel_u:.4f}  V: {rel_v:.4f}   (paper Table 1: {paper})")
    print(f"  per-trajectory mean   U: {rel_per_traj(up, U):.4f}  V: {rel_per_traj(vp, V):.4f}")
    print(f"  rolled-out frames only (t >= {W})  U: {rel(up[:, :, W:], U[:, :, W:]):.4f}  "
          f"V: {rel(vp[:, :, W:], V[:, :, W:]):.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"U_pred": up, "V_pred": vp, "rel_l2_u": rel_u, "rel_l2_v": rel_v, "args": vars(args)}, args.out)
    part.clear()
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
