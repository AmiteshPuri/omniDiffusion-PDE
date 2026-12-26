"""Evaluate ChronoSync (U|V + V|U composition) on coupled FHN test trajectories.

Paper settings (Table 13): W=16, 32 Heun steps, Lie splitting, kappa=0.25, n_boot_roll=1.
Metric: relative L2 over all test trajectories and frames, per field (Table 1).

Run from chronosync/ with PYTHONPATH set to it:
    python chronosync/evaluate.py
    python chronosync/evaluate.py --n 4 --n_steps 8      # quick check
"""

import argparse
import os
import time

import torch

from chronosync.inference import erdm_joint_rolling_sample_coupled, load_erdm_dataspace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_u", default="checkpoints/U/erdm/last.ckpt")
    ap.add_argument("--ckpt_v", default="checkpoints/V/erdm/last.ckpt")
    ap.add_argument("--test", default="data/FHN_dataset_uv_joint_test.pt")
    ap.add_argument("--out", default="results/chronosync_fhn.pt")
    ap.add_argument("--n", type=int, default=None, help="number of test trajectories (default: all)")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--n_steps", type=int, default=32)
    ap.add_argument("--kappa", type=float, default=0.25)
    ap.add_argument("--n_boot_roll", type=int, default=1)
    ap.add_argument("--splitting", default="lie", choices=["lie", "jacobi", "strang"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bu = load_erdm_dataspace(args.ckpt_u, device)
    bv = load_erdm_dataspace(args.ckpt_v, device)

    d = torch.load(args.test, map_location="cpu")
    N = d["U"].shape[0] if args.n is None else min(args.n, d["U"].shape[0])
    U, V = d["U"][:N, None].float(), d["V"][:N, None].float()          # [N,1,T,X]
    iu, iv = d["initU"][:N, None].float(), d["initV"][:N, None].float()
    T, n_cln, W = U.shape[2], 1, args.W

    preds_u, preds_v = [], []
    t0 = time.time()
    for s in range(0, N, args.batch):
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
        print(f"trajectories {e}/{N}  ({time.time() - t0:.0f} s)", flush=True)

    up, vp = torch.cat(preds_u), torch.cat(preds_v)
    rel_u = (torch.linalg.norm(up - U) / torch.linalg.norm(U)).item()
    rel_v = (torch.linalg.norm(vp - V) / torch.linalg.norm(V)).item()
    print(f"ChronoSync relative L2  U: {rel_u:.4f}  V: {rel_v:.4f}   (paper Table 1: U 0.009, V 0.005)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"U_pred": up, "V_pred": vp, "rel_l2_u": rel_u, "rel_l2_v": rel_v, "args": vars(args)}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
