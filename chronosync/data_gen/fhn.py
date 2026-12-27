"""Generate FitzHugh-Nagumo datasets in the format the ChronoSync scripts read.

Follows Appendix E.1 / Table 3 of the ChronoSync paper:
    du/dt = Du u_xx + u - u^3 - k - alpha v
    dv/dt = Dv v_xx + beta u - v
x in [-1, 1] (periodic, 128 points), t in [0, 2] (101 frames), RK4 with
CFL-subdivided output intervals, second-order central-difference Laplacian.

NOT specified in the paper (our assumptions): the GRF kernel, length scales and amplitudes,
and the linear-in-time interpolation of the prescribed field between output frames.
They were tuned so the conditional training data match the field std the paper's code lists
(U 0.8455, V 0.4833) and the conditional-trajectory errors in Table 1 (U 0.745, V 0.922).

Usage:
    python data_gen/fhn.py --n 10000 --mode cond  --out FHN_dataset_uv_cond_train.pt
    python data_gen/fhn.py --n 10000 --mode joint --out FHN_dataset_uv_joint_train.pt
    python data_gen/fhn.py --n 50    --mode joint --out FHN_dataset_uv_joint_test.pt --seed 1
"""

import argparse
import os

import torch

NX, NT, T_END = 128, 101, 2.0
DU, DV, K, ALPHA, BETA = 1e-3, 5e-3, 5e-3, 1.0, 1.0
CFL = 0.4
DX = 2.0 / NX
DT_OUT = T_END / (NT - 1)

# Assumed GRF settings (not given in the paper).
LX_INIT, LX_PRES, LT_PRES = 0.4, 0.4, 0.2
AMP_U, AMP_V = 0.6, 0.5


def grf_1d(n, length, amp, gen):
    """Periodic GRF on x with a squared-exponential spectrum, unit-std then scaled."""
    k = torch.fft.rfftfreq(NX, d=DX) * 2 * torch.pi
    spec = torch.exp(-0.25 * (k * length) ** 2)
    z = torch.randn(n, k.numel(), generator=gen, dtype=torch.cfloat)
    f = torch.fft.irfft(z * spec, n=NX)
    return amp * f / f.std(dim=-1, keepdim=True)


def grf_xt(n, amp, gen):
    """Space-time GRF [n, NT, NX]: periodic in x, smooth (non-periodic) in t."""
    nt_pad = 2 * NT  # generate on a doubled time grid and crop to avoid wrap-around
    kt = torch.fft.fftfreq(nt_pad, d=DT_OUT) * 2 * torch.pi
    kx = torch.fft.rfftfreq(NX, d=DX) * 2 * torch.pi
    spec = torch.exp(-0.25 * ((kt[:, None] * LT_PRES) ** 2 + (kx[None, :] * LX_PRES) ** 2))
    z = torch.randn(n, nt_pad, kx.numel(), generator=gen, dtype=torch.cfloat)
    f = torch.fft.irfft2(z * spec, s=(nt_pad, NX))[:, :NT]
    return amp * f / f.std(dim=(-2, -1), keepdim=True)


def lap(f):
    return (torch.roll(f, -1, -1) - 2 * f + torch.roll(f, 1, -1)) / DX**2


def rhs(u, v, u_pres=None, v_pres=None):
    """Coupled RHS; pass a prescribed field to freeze that coupling partner."""
    vv = v if v_pres is None else v_pres
    uu = u if u_pres is None else u_pres
    du = DU * lap(u) + u - u**3 - K - ALPHA * vv
    dv = DV * lap(v) + BETA * uu - v
    return du, dv


def integrate(u0, v0, u_pres=None, v_pres=None):
    """RK4 over NT-1 output intervals. Prescribed fields are [N, NT, NX] or None."""
    dt_stable = CFL * DX**2 / (2 * max(DU, DV))
    n_sub = max(1, int(torch.ceil(torch.tensor(DT_OUT / dt_stable)).item()))
    h = DT_OUT / n_sub

    def pres_at(p, j, s):  # linear interpolation inside output interval j, s in [0, 1]
        return None if p is None else (1 - s) * p[:, j] + s * p[:, j + 1]

    u, v = u0.clone(), v0.clone()
    us, vs = [u], [v]
    for j in range(NT - 1):
        for m in range(n_sub):
            s0, s1, s2 = m / n_sub, (m + 0.5) / n_sub, (m + 1) / n_sub
            a = [pres_at(u_pres, j, s) for s in (s0, s1, s2)]
            b = [pres_at(v_pres, j, s) for s in (s0, s1, s2)]
            k1 = rhs(u, v, a[0], b[0])
            k2 = rhs(u + 0.5 * h * k1[0], v + 0.5 * h * k1[1], a[1], b[1])
            k3 = rhs(u + 0.5 * h * k2[0], v + 0.5 * h * k2[1], a[1], b[1])
            k4 = rhs(u + h * k3[0], v + h * k3[1], a[2], b[2])
            u = u + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            v = v + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        us.append(u)
        vs.append(v)
    return torch.stack(us, 1), torch.stack(vs, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--mode", choices=["cond", "joint"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=500)
    args = p.parse_args()

    gen = torch.Generator().manual_seed(args.seed)
    keys = ["U", "V", "initU", "initV"] + (["condU", "condV"] if args.mode == "cond" else [])
    out = {k: [] for k in keys}
    for start in range(0, args.n, args.chunk):
        n = min(args.chunk, args.n - start)
        u0 = grf_1d(n, LX_INIT, AMP_U, gen).double()
        v0 = grf_1d(n, LX_INIT, AMP_V, gen).double()
        if args.mode == "joint":
            U, V = integrate(u0, v0)
        else:
            v_pres = grf_xt(n, AMP_V, gen).double()  # condU: prescribed V for the U|V solve
            u_pres = grf_xt(n, AMP_U, gen).double()  # condV: prescribed U for the V|U solve
            U, _ = integrate(u0, v0, v_pres=v_pres)
            _, V = integrate(u0, v0, u_pres=u_pres)
            out["condU"].append(v_pres.float())
            out["condV"].append(u_pres.float())
        out["U"].append(U.float())
        out["V"].append(V.float())
        out["initU"].append(U[:, :1].expand(-1, NT, -1).float())
        out["initV"].append(V[:, :1].expand(-1, NT, -1).float())
        print(f"{start + n}/{args.n}", flush=True)

    data = {k: torch.cat(v).contiguous() for k, v in out.items()}
    for k in ("U", "V"):
        print(f"{k}: shape {tuple(data[k].shape)} mean {data[k].mean():.4f} std {data[k].std():.4f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(data, args.out)


if __name__ == "__main__":
    main()
