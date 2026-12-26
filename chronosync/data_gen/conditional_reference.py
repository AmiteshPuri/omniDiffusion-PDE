"""'Conditional trajectories' reference row of Table 1 for FHN (no training).

For each coupled test trajectory, solve the two decoupled subproblems from the same initial state:
U | v_pres and V | u_pres, with the prescribed fields drawn from the same space-time GRF as the
conditional training data (data_gen/fhn.py). Their relative L2 against the coupled truth is the
error of using decoupled data as a stand-in for the coupled solution: the 0% point of the paper's
"conditional-to-oracle gap recovered" (App. J.3).

Run from chronosync/:
    python data_gen/conditional_reference.py
    python data_gen/conditional_reference.py --result results/chronosync_fhn.pt   # also prints ChronoSync's share of the gap to zero error
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from fhn import AMP_U, AMP_V, grf_xt, integrate  # noqa: E402


def rel(p, t):
    return (torch.linalg.norm(p - t) / torch.linalg.norm(t)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/FHN_dataset_uv_joint_test.pt")
    ap.add_argument("--result", default=None, help="evaluate.py output, to compare against")
    ap.add_argument("--out", default="results/conditional_reference_fhn.pt")
    ap.add_argument("--seed", type=int, default=2)
    args = ap.parse_args()

    d = torch.load(args.test, map_location="cpu")
    U, V = d["U"].double(), d["V"].double()                    # [N, T, X] coupled truth
    gen = torch.Generator().manual_seed(args.seed)
    v_pres = grf_xt(U.shape[0], AMP_V, gen).double()
    u_pres = grf_xt(U.shape[0], AMP_U, gen).double()
    Uc, _ = integrate(U[:, 0], V[:, 0], v_pres=v_pres)
    _, Vc = integrate(U[:, 0], V[:, 0], u_pres=u_pres)

    e_u, e_v = rel(Uc, U), rel(Vc, V)
    print(f"Conditional trajectories relative L2  U: {e_u:.4f}  V: {e_v:.4f}   (paper Table 1: U 0.745, V 0.922)")

    if args.result:
        r = torch.load(args.result, map_location="cpu")
        cu, cv = r["rel_l2_u"], r["rel_l2_v"]
        print(f"ChronoSync                            U: {cu:.4f}  V: {cv:.4f}")
        print(f"Gap to zero error recovered           U: {100 * (e_u - cu) / e_u:.1f}%  V: {100 * (e_v - cv) / e_v:.1f}%"
              "   (paper uses FNO-AR-Joint, not zero, as the 100% point)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"U_cond": Uc.float(), "V_cond": Vc.float(), "rel_l2_u": e_u, "rel_l2_v": e_v}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
