"""Evaluate a baseline on coupled test trajectories, with the same metric and output format as
chronosync/evaluate.py, so every Table 1 row comes out of one protocol.

Paper protocol (Table 13, App. H.2): the first W true frames are given as context (M2PDE gets only the
initial condition), then the rest is predicted. Relative L2 per field over all trajectories and frames.

Methods and the paper's sampler settings:
  erdm_joint    ERDM-Joint, 32 Heun steps, rolling window W
  fno_ar_joint  FNO-AR-Joint, deterministic, blocks of W
  m2pde         M2PDE over the whole trajectory, 1000 DDPM steps
  m2pde_ar      M2PDE-AR, blocks of W, 1000 DDPM steps

Run from chronosync/ (checkpoints default to where run_train.py and train_ar.py save them):
    python -m baselines.evaluate_baseline --method fno_ar_joint --case fhn
    python -m baselines.evaluate_baseline --method m2pde_ar --case fhn --n 2      # quick timing check, saved under results/ablation/
A stopped evaluation continues after its last finished batch when the same command runs again (<output>.partial).
"""

import argparse
import os
import time

import torch

from resume import PartialResults

CASES = {"fhn": dict(test="data/FHN_dataset_uv_joint_test.pt", W=16),
         "burgers": dict(test="data/burger_dataset_uv_joint_test.pt", W=50)}


def rel(p, t):
    return (torch.linalg.norm(p - t) / torch.linalg.norm(t)).item()


def rel_per_traj(p, t):
    return (torch.linalg.norm((p - t).flatten(1), dim=1) / torch.linalg.norm(t.flatten(1), dim=1)).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["erdm_joint", "fno_ar_joint", "m2pde", "m2pde_ar"])
    ap.add_argument("--case", choices=list(CASES), default="fhn")
    ap.add_argument("--ckpt", help="single checkpoint (erdm_joint, fno_ar_joint); default: where training saved it")
    ap.add_argument("--ckpt_u", help="U|V checkpoint (m2pde, m2pde_ar); default: where training saved it")
    ap.add_argument("--ckpt_v", help="V|U checkpoint (m2pde, m2pde_ar); default: where training saved it")
    ap.add_argument("--test", default=None)
    ap.add_argument("--out", default=None, help="default results/<method>_<case>.pt")
    ap.add_argument("--n", type=int, default=None, help="number of test trajectories (default: all)")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--n_steps", type=int, default=None, help="default 32 (ERDM) or 1000 (M2PDE)")
    ap.add_argument("--K_outer", type=int, default=2, help="M2PDE outer composition iterations")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    c = CASES[args.case]
    W = c["W"]
    test = args.test or c["test"]
    # a quick check on a few trajectories (--n) goes to results/ablation/, so it never stands in for the full result
    out = args.out or (f"results/ablation/{args.method}_{args.case}_n{args.n}.pt" if args.n is not None
                       else f"results/{args.method}_{args.case}.pt")
    m = args.method
    n_steps = args.n_steps or (32 if m == "erdm_joint" else 1000)
    sub = {"erdm_joint": "erdm", "m2pde": "ddpm", "m2pde_ar": "ddpm"}
    if m == "erdm_joint":
        args.ckpt = args.ckpt or f"checkpoints/erdm_joint/{args.case}/erdm/last.ckpt"
    elif m == "fno_ar_joint":
        args.ckpt = args.ckpt or f"checkpoints/fno_ar_joint/{args.case}/last.ckpt"
    else:
        args.ckpt_u = args.ckpt_u or f"checkpoints/{m}/{args.case}/U/{sub[m]}/last.ckpt"
        args.ckpt_v = args.ckpt_v or f"checkpoints/{m}/{args.case}/V/{sub[m]}/last.ckpt"

    if m == "erdm_joint":
        from baselines.erdm_joint.inference_ERDM2DJoint import (
            erdm_rolling_sample_joint, load_erdm_dataspace_joint, make_normalized_initial_window)
        bundle = load_erdm_dataspace_joint(args.ckpt, device)
    elif m == "fno_ar_joint":
        from baselines.fno_ar_joint.inference_FNOARJoint import fno_ar_joint_rolling_sample, load_fno_ar_joint
        bundle = load_fno_ar_joint(args.ckpt, device)
    elif m == "m2pde":
        from baselines.m2pde.inferencem2pde import joint_sample_m2pde, load_ddpm_dataspace
        bu, bv = load_ddpm_dataspace(args.ckpt_u, device), load_ddpm_dataspace(args.ckpt_v, device)
    else:
        from baselines.m2pde.inferencem2pdear import load_m2pde_ar_dataspace, m2pde_ar_joint_sample_m2pde
        bu, bv = load_m2pde_ar_dataspace(args.ckpt_u, device), load_m2pde_ar_dataspace(args.ckpt_v, device)

    d = torch.load(test, map_location="cpu")
    N = d["U"].shape[0] if args.n is None else min(args.n, d["U"].shape[0])
    U, V = d["U"][:N, None].float(), d["V"][:N, None].float()          # [N,1,T,X]
    iu, iv = d["initU"][:N, None].float(), d["initV"][:N, None].float()
    T = U.shape[2]

    part = PartialResults(out, args, [test] + [f for f in (args.ckpt, args.ckpt_u, args.ckpt_v) if f])
    start, preds_u, preds_v = part.load()
    t0 = time.time()
    for s in range(start, N, args.batch):
        e = min(s + args.batch, N)
        u, v = U[s:e], V[s:e]
        with torch.no_grad():
            if m == "erdm_joint":
                x0 = make_normalized_initial_window(bundle, torch.cat([u, v], 1)[:, :, :W].to(device), roll_steps=W)
                x, _ = erdm_rolling_sample_joint(bundle, torch.cat([iu[s:e], iv[s:e]], 1).to(device), x0,
                                                 roll_steps=W, n_cln=1, num_frames=T - 1, N_steps=n_steps,
                                                 verbose=False)
                up, vp = x[:, :1], x[:, 1:]
            elif m == "fno_ar_joint":
                x, _ = fno_ar_joint_rolling_sample(bundle, torch.cat([u, v], 1), num_frames=T - W, verbose=False)
                up, vp = x[:, :1], x[:, 1:]
            elif m == "m2pde":
                up, vp = joint_sample_m2pde(bu, bv, iu[s:e], iv[s:e], num_steps=n_steps, K_outer=args.K_outer)
            else:
                up, vp = m2pde_ar_joint_sample_m2pde(
                    bu, bv, u[:, :, :W], v[:, :, :W], iu[s:e, :, :1], iv[s:e, :, :1],
                    L_total=T, num_steps=n_steps, K_outer=args.K_outer, verbose=False)
        preds_u.append(up.float().cpu())
        preds_v.append(vp.float().cpu())
        part.save(e, preds_u, preds_v)
        print(f"trajectories {e}/{N}  ({time.time() - t0:.0f} s)", flush=True)

    up, vp = torch.cat(preds_u), torch.cat(preds_v)
    rel_u, rel_v = rel(up, U), rel(vp, V)
    print(f"{m} ({args.case}) relative L2  U: {rel_u:.4f}  V: {rel_v:.4f}")
    print(f"  per-trajectory mean   U: {rel_per_traj(up, U):.4f}  V: {rel_per_traj(vp, V):.4f}")
    print(f"  rolled-out frames only (t >= {W})  U: {rel(up[:, :, W:], U[:, :, W:]):.4f}  "
          f"V: {rel(vp[:, :, W:], V[:, :, W:]):.4f}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save({"U_pred": up, "V_pred": vp, "rel_l2_u": rel_u, "rel_l2_v": rel_v, "args": vars(args)}, out)
    part.clear()
    print(f"saved {out}")


if __name__ == "__main__":
    main()
