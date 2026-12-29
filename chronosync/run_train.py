"""Run the authors' training scripts unchanged, with the settings for this PC applied from outside.

The released files (chronosync/train.py and the four baselines) are not edited. This runner imports each
one, copies its `cfg` with our paths, window length and batch split (dataclasses.replace), patches a few
library calls for this process only, then calls the script's own main(cfg):

* Windows has no NCCL, and gloo fails on many hosts, so DDPStrategy(...) becomes "auto" (one GPU).
* ModelCheckpoint saves every 25 epochs unless the script says otherwise: each ERDM checkpoint is
  about 4 GB, and saving one every epoch wears the disk.
* After fit, the final weights are also written to <checkpoint dir>/last.ckpt.
* torch.load opens .pt data files with mmap=True, so files larger than RAM load from disk.
* After two optimizer steps it prints how much of the GPU's own memory the run takes. Past about 90%,
  Windows lends system RAM instead of failing, and every step then runs several times slower.
* A stopped run continues where it stopped (resume.py): the same command again picks up the newest
  checkpoint in the run's folder. Ctrl+C once lets the epoch finish, saves and stops; between stops it also
  saves every 15 minutes, so a crash or shutdown loses at most that much. --fresh starts again from epoch 0
  (the old folder is renamed, not deleted). A finished run says so and does nothing.

Usage, from chronosync/ (pinns env):
    python run_train.py chronosync --case fhn --field U
    python run_train.py erdm_joint --case fhn
    python run_train.py erdm_joint --case fhn --micro_batch 8     # same batch of 32, as 4 steps of 8
    python run_train.py m2pde      --case fhn --field U
    python run_train.py m2pde_ar   --case fhn --field U
    python run_train.py chronosync --case fhn --field U --W 8     # Fig. 18 window ablation
    python run_train.py chronosync --case fhn --field U --fresh   # start again from epoch 0
FNO-AR-Joint has its own new script: python -m baselines.fno_ar_joint.train_ar --case fhn
"""

import argparse
import functools
import importlib
import os
import sys
from dataclasses import replace

import pytorch_lightning as pl
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resume import ResumeCheckpoint, move_aside, newest_checkpoint  # noqa: E402

COND = {"fhn": "data/FHN_dataset_uv_cond_train.pt", "burgers": "data/burger_dataset_uv_cond_train.pt"}
JOINT = {"fhn": "data/FHN_dataset_uv_joint_train.pt", "burgers": "data/burger_dataset_uv_joint_train_10000.pt"}
W = {"fhn": 16, "burgers": 50}


class GpuMemoryCheck(pl.Callback):
    """Says once whether the run fits in the GPU's own memory (after two steps, so AdamW's state exists)."""
    done, start = False, 0

    def on_train_start(self, trainer, *args):
        self.start = trainer.global_step  # a resumed run starts at its checkpoint's step

    def on_train_batch_end(self, trainer, *args):
        if self.done or trainer.global_step < self.start + 2 or not torch.cuda.is_available():
            return
        self.done = True
        used = torch.cuda.max_memory_reserved() / 2**30
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        note = "fits" if used < 0.9 * total else (
            "TOO FULL: Windows moves the rest to system RAM and training runs several times slower."
            " Stop it and start again with a smaller --micro_batch")
        print(f"\n[run_train] GPU memory {used:.1f} of {total:.1f} GB: {note}\n", flush=True)


def apply_patches(module=None, resume=None):
    """Process-local fixes; the script files on disk stay as released. With `resume` (a ResumeCheckpoint),
    fit() starts from resume.ckpt_path unless the script passes its own ckpt_path."""
    if os.name == "nt" and module is not None and hasattr(module, "DDPStrategy"):
        module.DDPStrategy = lambda *a, **k: "auto"

    if not getattr(torch.load, "_mmap_patched", False):
        orig_load = torch.load

        @functools.wraps(orig_load)
        def load(f, *a, **k):
            if isinstance(f, (str, os.PathLike)) and str(f).endswith(".pt") and "mmap" not in k:
                try:
                    return orig_load(f, *a, mmap=True, **k)
                except (RuntimeError, TypeError, ValueError):  # old file format or no mmap support
                    pass
            return orig_load(f, *a, **k)
        load._mmap_patched = True
        torch.load = load

    if module is not None and hasattr(module, "ModelCheckpoint"):
        orig_ckpt = module.ModelCheckpoint
        module.ModelCheckpoint = lambda *a, **k: orig_ckpt(*a, **{"every_n_epochs": 25, **k})

    if not getattr(pl.Trainer, "_last_patched", False):
        class Trainer(pl.Trainer):
            _last_patched = True

            def __init__(self, *a, **k):
                cbs = k.get("callbacks") or []
                k["callbacks"] = [*(cbs if isinstance(cbs, (list, tuple)) else [cbs]), GpuMemoryCheck(),
                                  *([resume] if resume else [])]
                super().__init__(*a, **k)

            def fit(self, *a, **k):
                if resume and resume.ckpt_path and k.get("ckpt_path") is None:
                    # our own checkpoints hold more than tensors (loop and optimizer state)
                    k.update(ckpt_path=resume.ckpt_path, weights_only=False)
                out = super().fit(*a, **k)
                cb = self.checkpoint_callback
                if cb is not None and cb.dirpath:
                    self.save_checkpoint(os.path.join(cb.dirpath, "last.ckpt"))
                    ResumeCheckpoint.cleanup(cb.dirpath)
                return out
        pl.Trainer = Trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["chronosync", "erdm_joint", "m2pde", "m2pde_ar"])
    ap.add_argument("--case", choices=["fhn", "burgers"], default="fhn")
    ap.add_argument("--field", choices=["U", "V"], help="required for chronosync, m2pde, m2pde_ar")
    ap.add_argument("--epochs", type=int, default=None, help="default: the script's own")
    ap.add_argument("--W", type=int, default=None,
                    help="window length; default 16 (FHN) / 50 (Burgers). Another value is the Fig. 18 ablation")
    ap.add_argument("--micro_batch", type=int, choices=[1, 2, 4, 8, 16, 32], default=None,
                    help="samples per GPU step; gradient accumulation keeps the batch at 32. "
                         "Use a smaller one when the memory check says TOO FULL")
    ap.add_argument("--fresh", action="store_true",
                    help="start again from epoch 0; the old checkpoint folder is renamed, not deleted")
    a = ap.parse_args()
    if a.method != "erdm_joint" and a.field is None:
        ap.error("--field U or V is required for " + a.method)
    other = {"U": "V", "V": "U"}.get(a.field)
    burgers = a.case == "burgers"
    if a.W:
        W[a.case] = a.W
    tag = a.case if a.W is None else f"{a.case}_W{a.W}"
    out = f"checkpoints/{a.method}/{tag}" + (f"/{a.field}" if a.field else "")
    # 8 GB GPU: batch x accumulation = 32, the paper's effective batch (Table 12).
    bs, acc = (2, 16) if burgers else (16, 2)
    if a.fresh:
        move_aside(out)
    ckpt, info = newest_checkpoint(out)
    saved = info.get("settings", {})

    if a.method == "chronosync":
        mod = importlib.import_module("chronosync.train")
        run = replace(mod.cfg, data_path=COND[a.case], target_field=a.field, other_field=other,
                      rolling_roll_steps=W[a.case], batch_size=bs, grad_accum_steps=acc, out_dir=out)
        ep = "erdm_max_epochs"
    elif a.method == "erdm_joint":
        mod = importlib.import_module("baselines.erdm_joint.train")
        run = replace(mod.cfg, data_path=JOINT[a.case], rolling_roll_steps=W[a.case],
                      batch_size=bs, grad_accum_steps=acc, out_dir=out)
        ep = "erdm_max_epochs"
    elif a.method == "m2pde":  # whole trajectory per sample, so a smaller batch
        mod = importlib.import_module("baselines.m2pde.trainm2pde")
        bs, acc = (1, 32) if burgers else (4, 8)
        run = replace(mod.cfg, data_path=COND[a.case], target_field=a.field, other_field=other,
                      batch_size=bs, grad_accum_steps=acc, out_dir=out)
        ep = "ddpm_max_epochs"
    else:
        mod = importlib.import_module("baselines.m2pde.trainm2pdear")
        run = replace(mod.cfg, data_path=COND[a.case], target_field=a.field, block_frames=W[a.case],
                      batch_size=bs, grad_accum_steps=acc, out_dir=out)
        ep = "max_epochs"
    if a.epochs:
        run = replace(run, **{ep: a.epochs})
    if a.micro_batch:
        run = replace(run, batch_size=a.micro_batch, grad_accum_steps=32 // a.micro_batch)
    elif "batch_size" in saved:  # the split the run had before it stopped (same result, other speed and memory)
        run = replace(run, batch_size=saved["batch_size"], grad_accum_steps=saved["grad_accum_steps"])
    epochs = getattr(run, ep)

    if ckpt and info["epoch"] >= epochs:
        print(f"[run_train] already finished: {ckpt} is at epoch {info['epoch']} of {epochs}. "
              "Nothing to do; add --fresh to train it again from epoch 0.")
        return
    if saved.get("epochs", epochs) != epochs:
        print(f"[run_train] note: this run started with {saved['epochs']} epochs; with {epochs} the "
              "learning-rate schedule changes from here on")
    print(f"[run_train] continuing from {ckpt} (epoch {info['epoch']}, step {info['step']})" if ckpt
          else f"[run_train] no checkpoint in {out} yet: starting at epoch 0")
    resume = ResumeCheckpoint(ckpt, {"batch_size": run.batch_size, "grad_accum_steps": run.grad_accum_steps,
                                     "epochs": epochs})
    apply_patches(mod, resume)
    print(f"[run_train] {a.method} {a.case} field={a.field} data={run.data_path} out={run.out_dir} "
          f"batch={run.batch_size}x{run.grad_accum_steps} epochs={epochs}")
    mod.main(run)


if __name__ == "__main__":
    main()
