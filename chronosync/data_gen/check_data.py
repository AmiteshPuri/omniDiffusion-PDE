"""Check the data in data/ before training: format, size, and that it satisfies the paper's equations.

Run from chronosync/ (pinns env); it only reads the files and takes about a minute:
    python data_gen/check_data.py

1. Format: the keys, [N, T, X] shapes, float32, finite values and broadcast initial conditions the scripts
   read; N = 1,000 per training file (each training script keeps 5% of it for validation) and 50 tests.
2. Loaders: the authors' own dataset classes (ChronoSync, M2PDE, M2PDE-AR, ERDM-Joint) open each file.
3. Equations: the stored trajectories are put back into the PDEs of App. E.1 (FHN, eqs. 97-99) and
   App. E.2 (Burgers, eqs. 100-102), written out again below from the paper; the generators are not
   imported. A small residual means the data satisfy the equations. As a control, the same test with
   one term changed must give a large residual, which shows the test can tell the difference.
   FHN: centred time difference between the saved frames (about 1% from the frame spacing alone).
   Burgers: one saved frame per forward-Euler step, so the paper's scheme must hold to float32 precision.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_train import apply_patches  # noqa: E402  (opens .pt files with mmap=True)

FILES = {"fhn": dict(cond="data/FHN_dataset_uv_cond_train.pt", joint="data/FHN_dataset_uv_joint_train.pt",
                     test="data/FHN_dataset_uv_joint_test.pt"),
         "burgers": dict(cond="data/burger_dataset_uv_cond_train.pt",
                         joint="data/burger_dataset_uv_joint_train_10000.pt",
                         test="data/burger_dataset_uv_joint_test.pt")}
SHAPE = {"fhn": (101, 128), "burgers": (512, 256)}
PAPER_STD = {"fhn": (0.8455, 0.4833), "burgers": (0.7425, 0.7948)}  # conditional data, authors' train.py comments
TOL = {"fhn": 0.03, "burgers": 1e-3}  # residual limits; the controls must be 10x larger

problems = []


def report(ok, text):
    print(f"  [{'ok' if ok else 'PROBLEM'}] {text}")
    if not ok:
        problems.append(text)


def lap(f, dx):
    return (f.roll(-1, -1) - 2 * f + f.roll(1, -1)) / dx**2


def rel(a, b):
    return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()


# FHN, App. E.1: du/dt = Du u_xx + u - u^3 - k - alpha v ;  dv/dt = Dv v_xx + beta u - v
DU, DV, K, ALPHA, BETA, DX_F, DT_F = 1e-3, 5e-3, 5e-3, 1.0, 1.0, 2.0 / 128, 2.0 / 100


def fhn_rhs(f, partner, eq, coupling=True):
    if eq == "u":
        return DU * lap(f, DX_F) + f - f**3 - K - (ALPHA * partner if coupling else 0)
    return DV * lap(f, DX_F) + (BETA * partner if coupling else 0) - f


def fhn_resid(f, partner, eq, coupling=True):
    """Centred difference at frames 1..T-2 against the right-hand side there."""
    dfdt = (f[:, 2:] - f[:, :-2]) / (2 * DT_F)
    return rel(dfdt, fhn_rhs(f[:, 1:-1], partner[:, 1:-1], eq, coupling))


# Burgers, App. E.2: dv/dt = -(v^2)_x + nu v_xx + beta (c - c_ref) ;  dc/dt = -(v c)_x + D c_xx - lambda c
# Conservative first-order upwind fluxes, central Laplacian, forward Euler with dt = 1e-4 (one frame per step).
NU, DC, LAM, BETA_B, C_REF, DX_B, DT_B = 1e-2, 1e-2, 0.0, 1.0, 0.0, 1.0 / 256, 1e-4


def ddx(face_flux):  # face_flux[i] is the flux at x_{i+1/2}
    return (face_flux - face_flux.roll(1, -1)) / DX_B


def burgers_Fv(v, c, coupling=True, half_flux=False):
    vr = v.roll(-1, -1)
    flux = torch.where(v + vr >= 0, v**2, vr**2) * (0.5 if half_flux else 1.0)
    return -ddx(flux) + NU * lap(v, DX_B) + (BETA_B * (c - C_REF) if coupling else 0)


def burgers_Fc(c, v, coupling=True):
    vf = 0.5 * (v + v.roll(-1, -1)) * (1.0 if coupling else 0.0)
    return -ddx(vf * torch.where(vf >= 0, c, c.roll(-1, -1))) + DC * lap(c, DX_B) - LAM * c


def euler_resid(f, rhs):
    return rel((f[:, 1:] - f[:, :-1]) / DT_B, rhs)


def check_equations(case, kind, d, n):
    U, V = d["U"][:n].double(), d["V"][:n].double()
    tol = TOL[case]
    rows = []  # (label, residual, control label, control residual)
    if case == "fhn":
        pu, pv = (d["condU"][:n].double(), d["condV"][:n].double()) if kind == "cond" else (V, U)
        name_u = "u | prescribed v (condU)" if kind == "cond" else "u, coupled"
        name_v = "v | prescribed u (condV)" if kind == "cond" else "v, coupled"
        rows.append((name_u, fhn_resid(U, pu, "u"), "without -alpha v", fhn_resid(U, pu, "u", coupling=False)))
        rows.append((name_v, fhn_resid(V, pv, "v"), "without +beta u", fhn_resid(V, pv, "v", coupling=False)))
    else:  # U = velocity v, V = concentration c
        if kind == "cond":
            cp, vp = d["condU"][:n].double(), d["condV"][:n].double()
            rv = (euler_resid(U, burgers_Fv(U[:, :-1], cp[:, :-1])),
                  euler_resid(U, burgers_Fv(U[:, :-1], cp[:, :-1], half_flux=True)))
            rc = (euler_resid(V, burgers_Fc(V[:, :-1], vp[:, :-1])),
                  euler_resid(V, burgers_Fc(V[:, :-1], vp[:, :-1], coupling=False)))
            rows.append(("v | prescribed c (condU)", rv[0], "flux v^2/2 instead of v^2", rv[1]))
            rows.append(("c | prescribed v (condV)", rc[0], "without -(v c)_x", rc[1]))
        else:  # coupled solve: c^{n+1} from (c^n, v^n), then v^{n+1} from (v^n, c^{n+1})
            rc = (euler_resid(V, burgers_Fc(V[:, :-1], U[:, :-1])),
                  euler_resid(V, burgers_Fc(V[:, :-1], U[:, :-1], coupling=False)))
            rv = (euler_resid(U, burgers_Fv(U[:, :-1], V[:, 1:])),
                  euler_resid(U, burgers_Fv(U[:, :-1], V[:, 1:], half_flux=True)))
            rows.append(("c, coupled", rc[0], "without -(v c)_x", rc[1]))
            rows.append(("v, coupled", rv[0], "flux v^2/2 instead of v^2", rv[1]))
    for label, r, clabel, cr in rows:
        report(r < tol and cr > 10 * r,
               f"equation {label}: residual {r:.2e} (limit {tol:g}); control '{clabel}': {cr:.2e}")


def check_file(case, kind, path, n_expect, n_check):
    print(f"\n{path}")
    if not os.path.exists(path):
        report(False, f"{path} not found")
        return
    d = torch.load(path, map_location="cpu")
    need = ["U", "V", "initU", "initV"] + (["condU", "condV"] if kind == "cond" else [])
    missing = [k for k in need if k not in d]
    report(not missing, f"keys {sorted(d)}" + (f", missing {missing}" if missing else ""))
    if missing:
        return
    T, X = SHAPE[case]
    for k in need:
        x = d[k]
        report(tuple(x.shape) == (n_expect, T, X) and x.dtype == torch.float32,
               f"{k}: shape {tuple(x.shape)} {str(x.dtype).replace('torch.', '')} (expected {(n_expect, T, X)} float32)")
    finite = all(bool(torch.isfinite(d[k]).all()) for k in need if not k.startswith("init"))
    report(finite, "all values finite")
    for f in "UV":
        same = all(torch.equal(d[f"init{f}"][:, t], d[f][:, 0]) for t in (0, T // 2, T - 1))
        report(same, f"init{f} is the first frame of {f}, repeated over time")
    stats = "   ".join(f"{f} mean {d[f].mean():+.4f} std {d[f].std():.4f}" for f in "UV")
    if kind == "cond":
        pu, pv = PAPER_STD[case]
        su, sv = d["U"].std().item(), d["V"].std().item()
        report(abs(su / pu - 1) < 0.05 and abs(sv / pv - 1) < 0.05,
               f"{stats}   (authors' code lists std U {pu}, V {pv})")
    else:
        print(f"  {stats}")
    check_equations(case, kind, d, min(n_check, n_expect))


def check_loaders(case):
    print(f"\nThe authors' dataset classes on the {case} training files")
    import baselines.erdm_joint.train as ej
    import baselines.m2pde.trainm2pde as m2
    import baselines.m2pde.trainm2pdear as m2ar
    import chronosync.train as cs
    cond, joint = FILES[case]["cond"], FILES[case]["joint"]
    for f in "UV":
        cs_cond, cs_tgt = cs.TorchRDDatasetSingleField(cond, f)[0]
        m2_cond, m2_tgt = m2.TorchRDDatasetSingleField(cond, f)[0]
        store = m2ar.M2PDEARTrajectoryStore(cond, f)
        report(True, f"{f}: ChronoSync sample cond {tuple(cs_cond.shape)} target {tuple(cs_tgt.shape)}; "
                     f"M2PDE cond {tuple(m2_cond.shape)} target {tuple(m2_tgt.shape)}; "
                     f"M2PDE-AR store N={store.N} T={store.T} X={store.X}")
    ds = ej.TorchRDDatasetCoupled(joint)
    c, t = ds[0]
    n_val = max(1, int(0.05 * len(ds)))
    report(True, f"ERDM-Joint: {len(ds)} trajectories, sample cond {tuple(c.shape)} target {tuple(t.shape)}; "
                 f"every script trains on {len(ds) - n_val} and validates on {n_val}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["fhn", "burgers", "both"], default="both")
    ap.add_argument("--n_train", type=int, default=1000, help="expected trajectories per training file")
    ap.add_argument("--n_test", type=int, default=50, help="expected test trajectories")
    ap.add_argument("--n_check", type=int, default=20, help="trajectories per file used in the equation check")
    ap.add_argument("--no_loaders", action="store_true")
    args = ap.parse_args()
    apply_patches()
    for case in (["fhn", "burgers"] if args.case == "both" else [args.case]):
        print(f"\n===== {case} =====")
        for kind in ("cond", "joint", "test"):
            n = args.n_test if kind == "test" else args.n_train
            check_file(case, "cond" if kind == "cond" else "joint", FILES[case][kind], n, args.n_check)
        if not args.no_loaders:
            check_loaders(case)
    print("\n" + ("All checks passed." if not problems else f"{len(problems)} problem(s):\n  " + "\n  ".join(problems)))


if __name__ == "__main__":
    main()
