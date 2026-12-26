"""Paper-style FHN figures from your saved results (no model is run).

Makes, in results/figures/:
  fig5_spatiotemporal.png  like paper Fig. 5: coupled truth / conditional / ChronoSync (+ abs. error), u and v,
                           test samples 10 and 15, spatial index vs PDE time step
  fig7_rollout_error.png   like paper Fig. 7 (a, b): relative L2 vs rollout time step, conditional vs ChronoSync
  fhn_sample10.gif         animation of u(x) and v(x) over PDE time for one test sample

Run from chronosync/ after evaluate.py and data_gen/conditional_reference.py:
    python -m chronosync.plot_fhn
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402


def per_frame_rel(p, t):
    """Relative L2 per PDE frame over all trajectories and grid points; p, t: [N, T, X]."""
    return torch.linalg.norm((p - t).transpose(0, 1).flatten(1), dim=1) / torch.linalg.norm(
        t.transpose(0, 1).flatten(1), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/FHN_dataset_uv_joint_test.pt")
    ap.add_argument("--result", default="results/chronosync_fhn.pt")
    ap.add_argument("--cond", default="results/conditional_reference_fhn.pt")
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--samples", type=int, nargs=2, default=[10, 15])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = torch.load(args.test, map_location="cpu")
    r = torch.load(args.result, map_location="cpu")
    c = torch.load(args.cond, map_location="cpu")
    N = r["U_pred"].shape[0]
    truth = {"u": d["U"][:N].float(), "v": d["V"][:N].float()}
    cs = {"u": r["U_pred"][:, 0].float(), "v": r["V_pred"][:, 0].float()}
    cond = {"u": c["U_cond"][:N].float(), "v": c["V_cond"][:N].float()}
    samples = [s for s in args.samples if s < N] or [0]
    lim = {"u": 1.5, "v": 2.0}  # colour ranges used in the paper's Fig. 5

    # ---- Fig. 5 ----
    rows = [("Coupled truth", truth), ("Conditional", cond), ("ChronoSync", cs)]
    cols = [(f, s) for f in ("u", "v") for s in samples]
    fig, axes = plt.subplots(len(rows) + 1, len(cols), figsize=(3.2 * len(cols), 2.2 * (len(rows) + 1)),
                             sharex=True, sharey=True, constrained_layout=True)
    for j, (f, s) in enumerate(cols):
        for i, (name, src) in enumerate(rows):
            im = axes[i, j].imshow(src[f][s].T, origin="lower", aspect="auto", cmap="RdBu_r",
                                   vmin=-lim[f], vmax=lim[f])
            if j == 0:
                axes[i, j].set_ylabel(f"{name}\nspatial index")
            if i == 0:
                axes[i, j].set_title(f"{f}, sample {s}")
        if j in (len(samples) - 1, len(cols) - 1):
            fig.colorbar(im, ax=axes[:len(rows), j], shrink=0.8, label=f)
        err = (cs[f][s] - truth[f][s]).abs().T
        ime = axes[-1, j].imshow(err, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=0.1 * lim[f])
        axes[-1, j].set_xlabel("PDE time step")
        if j == 0:
            axes[-1, j].set_ylabel("|ChronoSync - truth|\nspatial index")
        if j in (len(samples) - 1, len(cols) - 1):
            fig.colorbar(ime, ax=axes[-1, j], shrink=0.8, label="abs. error")
    fig.suptitle("FitzHugh-Nagumo (cf. paper Fig. 5)")
    fig.savefig(os.path.join(args.out_dir, "fig5_spatiotemporal.png"), dpi=150)
    plt.close(fig)

    # ---- Fig. 7 ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    for ax, f, tag in zip(axes, ("u", "v"), ("(a)", "(b)")):
        ax.plot(per_frame_rel(cond[f], truth[f]), label="Conditional", color="tab:gray")
        ax.plot(per_frame_rel(cs[f], truth[f]), label="ChronoSync", color="tab:red")
        ax.axvline(15, color="k", ls=":", lw=0.8)
        ax.set_title(f"{tag} FHN: {f}")
        ax.set_xlabel("Rollout time step")
        ax.set_ylabel(r"Relative $\ell_2$ error")
        ax.set_ylim(bottom=0)
    axes[0].legend()
    fig.suptitle(f"Rollout error over PDE time, {N} test trajectories (cf. paper Fig. 7); dotted: end of given context")
    fig.savefig(os.path.join(args.out_dir, "fig7_rollout_error.png"), dpi=150)
    plt.close(fig)

    # ---- Animation ----
    s = samples[0]
    x = torch.linspace(-1, 1, truth["u"].shape[-1] + 1)[:-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    lines = {}
    for ax, f in zip(axes, ("u", "v")):
        lines[f] = [ax.plot(x, src[f][s, 0], label=name, color=col, lw=lw)[0]
                    for (name, src), col, lw in zip(rows, ("k", "tab:gray", "tab:red"), (2.0, 1.0, 1.2))]
        ax.set_ylim(-lim[f], lim[f])
        ax.set_xlabel("x")
        ax.set_ylabel(f)
    axes[0].legend(loc="upper right", fontsize=8)
    title = fig.suptitle("")

    def update(t):
        for f in ("u", "v"):
            for ln, (_, src) in zip(lines[f], rows):
                ln.set_ydata(src[f][s, t])
        title.set_text(f"FHN test sample {s}, PDE time step {t}" + ("  (given context)" if t < 16 else ""))
        return [ln for f in lines for ln in lines[f]] + [title]

    FuncAnimation(fig, update, frames=truth["u"].shape[1], interval=80).save(
        os.path.join(args.out_dir, f"fhn_sample{s}.gif"), writer=PillowWriter(fps=12), dpi=70)
    plt.close(fig)
    print(f"saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
