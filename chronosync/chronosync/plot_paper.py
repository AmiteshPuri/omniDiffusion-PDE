"""Paper-style figures for FHN and Burgers from your saved result files. Reads files only; runs no model.

Makes, in results/figures/<case>/:
  fig5_fhn_spatiotemporal.png / fig6_burgers_spatiotemporal.png
        like paper Fig. 5 / 6: rows coupled truth, conditional, M2PDE-AR, GenCP-AR, ChronoSync, ERDM-Joint,
        FNO-AR-Joint (each row only if its result file exists), plus ChronoSync's absolute error;
        columns both fields for test samples 10 and 15; spatial index vs PDE time step
  fig7_<case>_rollout_error.png
        like paper Fig. 7: relative L2 vs rollout time step for every method found
        (FHN panels (a) u, (b) v; Burgers panel (c) c, plus v)
  <case>_sample<s>.gif
        animation of both fields over PDE time for one test sample

Result files it looks for in results/: conditional_reference_<case>.pt (data_gen/conditional_reference.py),
chronosync_<case>.pt (chronosync/evaluate.py), <method>_<case>.pt (baselines/evaluate_baseline.py).
A file whose first frame does not match the test file (for example one made from older data) is skipped
with a warning.

Run from chronosync/:
    python -m chronosync.plot_paper --case fhn
    python -m chronosync.plot_paper --case burgers
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

CASE = {
    "fhn": dict(test="data/FHN_dataset_uv_joint_test.pt", W=16, fields=("u", "v"), title="FitzHugh-Nagumo",
                fig="fig5_fhn_spatiotemporal.png", paper_fig="Fig. 5", lim=(1.5, 2.0), x=(-1.0, 1.0)),
    "burgers": dict(test="data/burger_dataset_uv_joint_test.pt", W=50, fields=("v", "c"), title="Burgers",
                    fig="fig6_burgers_spatiotemporal.png", paper_fig="Fig. 6", lim=None, x=(0.0, 1.0)),
}
# Paper order of rows (Fig. 5/6) and lines (Fig. 7); M2PDE (full trajectory) is not in those figures.
METHODS = [("conditional_reference", "Conditional", "tab:gray"), ("m2pde_ar", "M2PDE-AR", "tab:blue"),
           ("gencp_ar", "GenCP-AR", "tab:green"), ("chronosync", "ChronoSync", "tab:red"),
           ("erdm_joint", "ERDM-Joint", "tab:purple"), ("fno_ar_joint", "FNO-AR-Joint", "tab:orange")]


def per_frame_rel(p, t):
    """Relative L2 per PDE frame over all trajectories and grid points; p, t: [N, T, X]."""
    return torch.linalg.norm((p - t).transpose(0, 1).flatten(1), dim=1) / torch.linalg.norm(
        t.transpose(0, 1).flatten(1), dim=1)


def load_methods(results, case, truth):
    """{name: (label, colour, {field: [N, T, X]})} for every result file that matches the test file."""
    found = {}
    for key, label, col in METHODS:
        p = os.path.join(results, f"{key}_{case}.pt")
        if not os.path.exists(p):
            continue
        r = torch.load(p, map_location="cpu")
        if key == "conditional_reference":
            pu, pv = r["U_cond"].float(), r["V_cond"].float()
        else:
            pu, pv = r["U_pred"][:, 0].float(), r["V_pred"][:, 0].float()
        n = min(pu.shape[0], truth[0].shape[0])
        if pu.shape[1:] != truth[0].shape[1:]:
            print(f"[skip] {p}: shape {tuple(pu.shape)} does not match the test file {tuple(truth[0].shape)}")
            continue
        e0 = (torch.linalg.norm(pu[:n, 0] - truth[0][:n, 0]) / torch.linalg.norm(truth[0][:n, 0])).item()
        if e0 > 0.5:
            print(f"[skip] {p}: its first frame does not match the test file (rel. diff {e0:.2f}); "
                  "it was probably made from other data")
            continue
        found[key] = (label, col, (pu, pv))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASE), default="fhn")
    ap.add_argument("--test", default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out_dir", default=None, help="default results/figures/<case>")
    ap.add_argument("--samples", type=int, nargs=2, default=[10, 15])
    args = ap.parse_args()
    c = CASE[args.case]
    out_dir = args.out_dir or os.path.join(args.results, "figures", args.case)
    os.makedirs(out_dir, exist_ok=True)

    d = torch.load(args.test or c["test"], map_location="cpu")
    truth = (d["U"].float(), d["V"].float())
    methods = load_methods(args.results, args.case, truth)
    if not methods:
        print("no matching result files found in", args.results)
        return
    N = min([truth[0].shape[0]] + [m[2][0].shape[0] for m in methods.values()])
    truth = tuple(t[:N] for t in truth)
    methods = {k: (lab, col, tuple(x[:N] for x in xs)) for k, (lab, col, xs) in methods.items()}
    samples = [s for s in args.samples if s < N] or [0]
    T = truth[0].shape[1]
    if c["lim"] is not None:
        lim = c["lim"]  # colour ranges used in the paper's Fig. 5
    else:
        lim = tuple(float(t[samples].abs().flatten().quantile(0.995)) for t in truth)
    print("using:", ", ".join(m[0] for m in methods.values()), f"on {N} test trajectories")

    # ---- Fig. 5 / 6: space-time maps ----
    rows = [("Coupled truth", truth)] + [(lab, xs) for lab, _, xs in methods.values()]
    has_cs = "chronosync" in methods
    n_rows = len(rows) + (1 if has_cs else 0)
    cols = [(i, s) for i in (0, 1) for s in samples]
    fig, axes = plt.subplots(n_rows, len(cols), figsize=(3.2 * len(cols), 1.9 * n_rows),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for j, (fi, s) in enumerate(cols):
        last_col_of_field = j in (len(samples) - 1, len(cols) - 1)
        for i, (name, src) in enumerate(rows):
            im = axes[i, j].imshow(src[fi][s].T, origin="lower", aspect="auto", cmap="RdBu_r",
                                   vmin=-lim[fi], vmax=lim[fi])
            if j == 0:
                axes[i, j].set_ylabel(f"{name}\nspatial index", fontsize=8)
            if i == 0:
                axes[i, j].set_title(f"{c['fields'][fi]}, sample {s}")
        if last_col_of_field:
            fig.colorbar(im, ax=axes[:len(rows), j], shrink=0.8, label=c["fields"][fi])
        if has_cs:
            err = (methods["chronosync"][2][fi][s] - truth[fi][s]).abs().T
            ime = axes[-1, j].imshow(err, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=0.1 * lim[fi])
            if j == 0:
                axes[-1, j].set_ylabel("|ChronoSync - truth|\nspatial index", fontsize=8)
            if last_col_of_field:
                fig.colorbar(ime, ax=axes[-1, j], shrink=0.8, label="abs. error")
        axes[-1, j].set_xlabel("PDE time step")
    fig.suptitle(f"{c['title']} (cf. paper {c['paper_fig']})")
    fig.savefig(os.path.join(out_dir, c["fig"]), dpi=150)
    plt.close(fig)

    # ---- Fig. 7: rollout error over PDE time ----
    panels = [(0, "(a) FHN: u"), (1, "(b) FHN: v")] if args.case == "fhn" else [(1, "(c) Burgers: c"), (0, "Burgers: v")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.2), constrained_layout=True, squeeze=False)
    for ax, (fi, title) in zip(axes[0], panels):
        for lab, col, xs in methods.values():
            ax.plot(per_frame_rel(xs[fi], truth[fi]), label=lab, color=col, lw=1.2)
        ax.axvline(c["W"] - 1, color="k", ls=":", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Rollout time step")
        ax.set_ylabel(r"Relative $\ell_2$ error")
        ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Rollout error over PDE time, {N} test trajectories (cf. paper Fig. 7); dotted: end of given context")
    fig.savefig(os.path.join(out_dir, f"fig7_{args.case}_rollout_error.png"), dpi=150)
    plt.close(fig)

    # ---- Animation ----
    s = samples[0]
    X = truth[0].shape[-1]
    x = torch.linspace(c["x"][0], c["x"][1], X + 1)[:-1]
    frames = range(0, T, 1 if T <= 128 else 4)
    lines_src = [("Coupled truth", "k", 2.0, truth)] + [(lab, col, 1.1, xs) for lab, col, xs in methods.values()]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    lines = []
    for fi, ax in enumerate(axes):
        lines.append([ax.plot(x, src[fi][s, 0], label=lab, color=col, lw=lw)[0] for lab, col, lw, src in lines_src])
        ax.set_ylim(-1.1 * lim[fi], 1.1 * lim[fi])
        ax.set_xlabel("x")
        ax.set_ylabel(c["fields"][fi])
    axes[0].legend(loc="upper right", fontsize=7)
    title = fig.suptitle("")

    def update(t):
        for fi in (0, 1):
            for ln, (_, _, _, src) in zip(lines[fi], lines_src):
                ln.set_ydata(src[fi][s, t])
        title.set_text(f"{c['title']} test sample {s}, PDE time step {t}" + ("  (given context)" if t < c["W"] else ""))
        return [ln for ls in lines for ln in ls] + [title]

    FuncAnimation(fig, update, frames=frames, interval=80).save(
        os.path.join(out_dir, f"{args.case}_sample{s}.gif"), writer=PillowWriter(fps=12), dpi=70)
    plt.close(fig)
    print(f"saved figures to {out_dir}")


if __name__ == "__main__":
    main()
