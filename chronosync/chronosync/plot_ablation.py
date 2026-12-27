"""FHN ablation figures like paper Figs. 17-19, from result files chronosync/evaluate.py writes. Runs no model.

  Fig. 17  relaxation kappa in {0.25, 0.675, 1.0}       python -m chronosync.evaluate --case fhn --kappa 0.675
  Fig. 18  window length W in {4, 8, 16, 32}             needs models trained with run_train.py --W 8, then
                                                         python -m chronosync.evaluate --case fhn --W 8
  Fig. 19  bootstrap rollouts n_boot in {0, 1, 2}        python -m chronosync.evaluate --case fhn --n_boot_roll 2

The paper setting (kappa 0.25, W 16, n_boot 1) is results/chronosync_fhn.pt; the others are
results/ablation/fhn_<setting>.pt. Points without a file are left out.

Run from chronosync/:
    python -m chronosync.plot_ablation
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

SWEEPS = [("kappa", [0.25, 0.675, 1.0], 0.25, r"Relaxation parameter $\kappa$", "fig17_fhn_kappa.png"),
          ("W", [4, 8, 16, 32], 16, "Window length W", "fig18_fhn_window.png"),
          ("nboot", [0, 1, 2], 1, r"Number of bootstrap rollouts $n_{boot}$", "fig19_fhn_nboot.png")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="fhn")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    out_dir = os.path.join(args.results, "figures", args.case)
    os.makedirs(out_dir, exist_ok=True)
    for name, values, paper_value, label, fname in SWEEPS:
        xs, eu, ev = [], [], []
        for v in values:
            p = (os.path.join(args.results, f"chronosync_{args.case}.pt") if v == paper_value
                 else os.path.join(args.results, "ablation", f"{args.case}_{name}{v:g}.pt"))
            if os.path.exists(p):
                r = torch.load(p, map_location="cpu")
                xs.append(v), eu.append(r["rel_l2_u"]), ev.append(r["rel_l2_v"])
                print(f"{name}={v:g}: U {r['rel_l2_u']:.4f}  V {r['rel_l2_v']:.4f}   ({p})")
        if len(xs) < 2:
            print(f"{name}: fewer than 2 result files, figure skipped")
            continue
        fig, ax = plt.subplots(figsize=(4.4, 3.2), constrained_layout=True)
        ax.plot(xs, eu, "o-", label="u")
        ax.plot(xs, ev, "s-", label="v")
        ax.set_xticks(values)
        ax.set_xlabel(label)
        ax.set_ylabel(r"Relative $\ell_2$ error")
        ax.legend()
        ax.set_title(f"ChronoSync sensitivity, {args.case.upper()}")
        fig.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close(fig)
    print(f"saved figures to {out_dir}")


if __name__ == "__main__":
    main()
