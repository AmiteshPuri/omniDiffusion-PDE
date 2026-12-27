"""Print your versions of Table 1 (relative L2) and Table 15 (conditional-to-oracle gap recovered) next to
the paper's numbers, from the result files the evaluation scripts write. Reads files only; runs no model.

Expected files in results/ (missing ones are shown as "-"):
    conditional_reference_<case>.pt   data_gen/conditional_reference.py
    chronosync_<case>.pt              chronosync/evaluate.py
    <method>_<case>.pt                baselines/evaluate_baseline.py (m2pde, m2pde_ar, erdm_joint, fno_ar_joint)

Run from chronosync/:
    python -m chronosync.table1 --case fhn
    python -m chronosync.table1 --case burgers
"""

import argparse
import os

import torch

# Paper Table 1 (U, V). Burgers reports only c, which is V in the files.
PAPER = {
    "fhn": {"conditional_reference": (0.745, 0.922), "m2pde": (0.013, 0.01), "m2pde_ar": (0.007, 0.006),
            "gencp_ar": (0.027, 0.055), "chronosync": (0.009, 0.005), "erdm_joint": (0.007, 0.007),
            "fno_ar_joint": (0.003, 0.003)},
    "burgers": {"conditional_reference": (None, 0.504), "m2pde": (None, 0.131), "m2pde_ar": (None, 0.1),
                "gencp_ar": (None, 0.067), "chronosync": (None, 0.025), "erdm_joint": (None, 0.008),
                "fno_ar_joint": (None, 0.008)},
}
TEST = {"fhn": "data/FHN_dataset_uv_joint_test.pt", "burgers": "data/burger_dataset_uv_joint_test.pt"}
NAMES = {"conditional_reference": "Conditional trajectories", "m2pde": "M2PDE", "m2pde_ar": "M2PDE-AR",
         "gencp_ar": "GenCP-AR", "chronosync": "ChronoSync", "erdm_joint": "ERDM-Joint",
         "fno_ar_joint": "FNO-AR-Joint"}


def fmt(x):
    return "    -" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(PAPER), default="fhn")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()

    u0 = torch.load(TEST[a.case], map_location="cpu")["U"][:, 0].float()  # first frame of every test trajectory
    mine = {}
    for m in PAPER[a.case]:
        p = os.path.join(a.results, f"{m}_{a.case}.pt")
        if os.path.exists(p):
            r = torch.load(p, map_location="cpu")
            pu0 = (r["U_cond"][:, 0] if "U_cond" in r else r["U_pred"][:, 0, 0]).float()
            n = min(len(pu0), len(u0))
            if pu0.shape[-1] != u0.shape[-1] or (
                    torch.linalg.norm(pu0[:n] - u0[:n]) / torch.linalg.norm(u0[:n])).item() > 0.5:
                print(f"[skip] {p}: made from other data than {TEST[a.case]}")
                continue
            mine[m] = (r["rel_l2_u"], r["rel_l2_v"])

    print(f"Table 1 ({a.case}): relative L2, yours vs paper.  U = {'u' if a.case == 'fhn' else 'velocity v'}, "
          f"V = {'v' if a.case == 'fhn' else 'concentration c'}")
    print(f"{'method':26s} {'U yours':>8s} {'U paper':>8s}   {'V yours':>8s} {'V paper':>8s}")
    for m, (pu, pv) in PAPER[a.case].items():
        yu, yv = mine.get(m, (None, None))
        print(f"{NAMES[m]:26s} {fmt(yu):>8s} {fmt(pu):>8s}   {fmt(yv):>8s} {fmt(pv):>8s}")

    c, o = mine.get("conditional_reference"), mine.get("fno_ar_joint")
    print(f"\nTable 15 ({a.case}): gap recovered, % (conditional = 0, FNO-AR-Joint = 100)")
    if c is None or o is None:
        print("  needs results for both the conditional reference and FNO-AR-Joint")
        return
    for m in ("m2pde", "m2pde_ar", "chronosync", "erdm_joint"):
        if m in mine:
            g = [100 * (c[i] - mine[m][i]) / (c[i] - o[i]) for i in (0, 1)]
            print(f"  {NAMES[m]:24s} U {g[0]:6.1f}   V {g[1]:6.1f}")


if __name__ == "__main__":
    main()
