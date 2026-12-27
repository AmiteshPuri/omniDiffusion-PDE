"""'Conditional trajectories' reference row of Table 1 (no model, no training) for FHN or Burgers.

For each coupled test trajectory, solve the two decoupled subproblems from the same initial state, with the
prescribed partner field drawn from the same space-time GRF as the conditional training data
(data_gen/fhn.py, data_gen/burgers.py). Their relative L2 against the coupled truth is the error of using
decoupled data as a stand-in for the coupled solution: the 0% point of the paper's "conditional-to-oracle
gap recovered" (App. J.3). chronosync/table1.py prints the full table from these files.

Run from chronosync/:
    python data_gen/conditional_reference.py --case fhn
    python data_gen/conditional_reference.py --case burgers
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import burgers  # noqa: E402
import fhn  # noqa: E402

TEST = {"fhn": "data/FHN_dataset_uv_joint_test.pt", "burgers": "data/burger_dataset_uv_joint_test.pt"}
PAPER = {"fhn": "U 0.745, V 0.922", "burgers": "c (V) 0.504"}


def rel(p, t):
    return (torch.linalg.norm(p - t) / torch.linalg.norm(t)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(TEST), default="fhn")
    ap.add_argument("--test", default=None)
    ap.add_argument("--result", default=None, help="evaluate.py output, to compare against")
    ap.add_argument("--out", default=None, help="default results/conditional_reference_<case>.pt")
    ap.add_argument("--seed", type=int, default=2)
    args = ap.parse_args()
    test = args.test or TEST[args.case]
    out = args.out or f"results/conditional_reference_{args.case}.pt"

    d = torch.load(test, map_location="cpu")
    U, V = d["U"].double(), d["V"].double()                    # [N, T, X] coupled truth
    N = U.shape[0]
    gen = torch.Generator().manual_seed(args.seed)
    if args.case == "fhn":
        v_pres = fhn.grf_xt(N, fhn.AMP_V, gen).double()        # prescribed V for U | V
        u_pres = fhn.grf_xt(N, fhn.AMP_U, gen).double()        # prescribed U for V | U
        Uc, _ = fhn.integrate(U[:, 0], V[:, 0], v_pres=v_pres)
        _, Vc = fhn.integrate(U[:, 0], V[:, 0], u_pres=u_pres)
    else:                                                      # U = velocity v, V = concentration c
        c_pres = burgers.grf_xt(N, burgers.AMP_C, gen).double()
        v_pres = burgers.grf_xt(N, burgers.AMP_V, gen).double()
        Uc, _ = burgers.integrate(U[:, 0], V[:, 0], c_pres=c_pres)
        _, Vc = burgers.integrate(U[:, 0], V[:, 0], v_pres=v_pres)

    e_u, e_v = rel(Uc, U), rel(Vc, V)
    print(f"Conditional trajectories ({args.case}) relative L2  U: {e_u:.4f}  V: {e_v:.4f}"
          f"   (paper Table 1: {PAPER[args.case]})")

    if args.result:
        r = torch.load(args.result, map_location="cpu")
        cu, cv = r["rel_l2_u"], r["rel_l2_v"]
        print(f"ChronoSync                            U: {cu:.4f}  V: {cv:.4f}")
        print(f"Gap to zero error recovered           U: {100 * (e_u - cu) / e_u:.1f}%  V: {100 * (e_v - cv) / e_v:.1f}%"
              "   (paper uses FNO-AR-Joint, not zero, as the 100% point; see chronosync/table1.py)")

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save({"U_cond": Uc.float(), "V_cond": Vc.float(), "rel_l2_u": e_u, "rel_l2_v": e_v}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
