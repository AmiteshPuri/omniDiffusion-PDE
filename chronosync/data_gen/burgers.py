"""Generate viscous Burgers + transport datasets in the format the ChronoSync scripts read.

Follows Appendix E.2 / Table 4 of the ChronoSync paper:
    dv/dt = -d/dx(v^2) + nu v_xx + beta (c - c_ref)
    dc/dt = -d/dx(v c) + D c_xx - lambda c
x in [0, 1] (periodic, 256 points), dt = 1e-4, 512 output frames (one per step, t = 0 included),
conservative first-order upwind fluxes, second-order central-difference Laplacian, forward Euler.
Coupled solve: advance c with (c^n, v^n), then v with (v^n, c^{n+1}).
In the files, U is the velocity v and V is the concentration c.

NOT specified in the paper (our assumptions): the GRF kernel, length scales and amplitudes. They were
chosen so the conditional training data match the field std the paper's code lists (U 0.7425, V 0.7948)
and the conditional-trajectory error for c in Table 1 (0.504).

Size: one float32 [N, 512, 256] tensor is N * 0.52 MB, so a 10,000-trajectory conditional file is
about 21 GB (4 such tensors). initU/initV are stored as broadcast views and cost almost nothing.

Usage:
    python data_gen/burgers.py --n 2000 --mode cond  --out data/burger_dataset_uv_cond_train.pt
    python data_gen/burgers.py --n 2000 --mode joint --out data/burger_dataset_uv_joint_train_10000.pt
    python data_gen/burgers.py --n 50   --mode joint --out data/burger_dataset_uv_joint_test.pt --seed 1
"""

import argparse
import os

import torch

NX, NT, DT = 256, 512, 1e-4
NU, D, LAM, BETA, C_REF = 1e-2, 1e-2, 0.0, 1.0, 0.0
DX = 1.0 / NX
T_SPAN = (NT - 1) * DT

# Assumed GRF settings (not given in the paper).
LX, LT = 0.075, 0.5 * T_SPAN
AMP_V, AMP_C = 0.81, 0.83


def _norm(f, amp, dims):
    f = f - f.mean(dim=-1, keepdim=True)  # zero spatial mean (paper stats have mean ~0)
    return amp * f / f.std(dim=dims, keepdim=True)


def grf_1d(n, amp, gen):
    k = torch.fft.rfftfreq(NX, d=DX) * 2 * torch.pi
    z = torch.randn(n, k.numel(), generator=gen, dtype=torch.cfloat)
    return _norm(torch.fft.irfft(z * torch.exp(-0.25 * (k * LX) ** 2), n=NX), amp, (-1,))


def grf_xt(n, amp, gen):
    nt_pad = 2 * NT
    kt = torch.fft.fftfreq(nt_pad, d=DT) * 2 * torch.pi
    kx = torch.fft.rfftfreq(NX, d=DX) * 2 * torch.pi
    spec = torch.exp(-0.25 * ((kt[:, None] * LT) ** 2 + (kx[None, :] * LX) ** 2))
    z = torch.randn(n, nt_pad, kx.numel(), generator=gen, dtype=torch.cfloat)
    return _norm(torch.fft.irfft2(z * spec, s=(nt_pad, NX))[:, :NT], amp, (-2, -1))


def lap(f):
    return (torch.roll(f, -1, -1) - 2 * f + torch.roll(f, 1, -1)) / DX**2


def div(flux_face):
    """flux_face[i] is the flux at x_{i+1/2}; returns (F_{i+1/2} - F_{i-1/2}) / dx."""
    return (flux_face - torch.roll(flux_face, 1, -1)) / DX


def f_v(v, c):
    vr = torch.roll(v, -1, -1)
    flux = torch.where(v + vr >= 0, v**2, vr**2)  # upwind on the wave speed 2v of f(v) = v^2
    return -div(flux) + NU * lap(v) + BETA * (c - C_REF)


def f_c(c, v):
    v_face = 0.5 * (v + torch.roll(v, -1, -1))
    flux = v_face * torch.where(v_face >= 0, c, torch.roll(c, -1, -1))
    return -div(flux) + D * lap(c) - LAM * c


def integrate(v0, c0, v_pres=None, c_pres=None):
    """Forward Euler over NT-1 steps. Prescribed fields are [N, NT, NX] or None."""
    v, c = v0.clone(), c0.clone()
    vs, cs = [v], [c]
    for j in range(NT - 1):
        vj = v if v_pres is None else v_pres[:, j]
        c = c + DT * f_c(c, vj)
        cj = c if c_pres is None else c_pres[:, j]
        v = v + DT * f_v(v, cj)
        vs.append(v)
        cs.append(c)
    return torch.stack(vs, 1), torch.stack(cs, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--mode", choices=["cond", "joint"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=250)
    args = p.parse_args()

    gen = torch.Generator().manual_seed(args.seed)
    keys = ["U", "V", "init"] + (["condU", "condV"] if args.mode == "cond" else [])
    out = {k: [] for k in keys}
    for start in range(0, args.n, args.chunk):
        n = min(args.chunk, args.n - start)
        v0 = grf_1d(n, AMP_V, gen).double()
        c0 = grf_1d(n, AMP_C, gen).double()
        if args.mode == "joint":
            U, V = integrate(v0, c0)
        else:
            c_pres = grf_xt(n, AMP_C, gen).double()  # condU: prescribed c for the v|c solve
            v_pres = grf_xt(n, AMP_V, gen).double()  # condV: prescribed v for the c|v solve
            U, _ = integrate(v0, c0, c_pres=c_pres)
            _, V = integrate(v0, c0, v_pres=v_pres)
            out["condU"].append(c_pres.float())
            out["condV"].append(v_pres.float())
        if not (torch.isfinite(U).all() and torch.isfinite(V).all()):
            raise RuntimeError("non-finite values; lower the GRF amplitudes")
        out["U"].append(U.float())
        out["V"].append(V.float())
        out["init"].append(torch.stack([v0, c0], 1).float())
        print(f"{start + n}/{args.n}", flush=True)

    init = torch.cat(out.pop("init"))
    data = {k: torch.cat(v) for k, v in out.items()}
    data["initU"] = init[:, :1].expand(-1, NT, -1)  # broadcast view: saved at [N, 1, X] cost
    data["initV"] = init[:, 1:].expand(-1, NT, -1)
    for k in ("U", "V"):
        print(f"{k}: shape {tuple(data[k].shape)} mean {data[k].mean():.4f} std {data[k].std():.4f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(data, args.out)


if __name__ == "__main__":
    main()
