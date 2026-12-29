"""Continue a stopped run where it stopped. Our file: the authors' scripts are not edited.

Training (run_train.py, baselines/fno_ar_joint/train_ar.py):
  newest_checkpoint(folder)  finds the checkpoint with the most optimizer steps under the run's folder;
                             Trainer.fit is given it as ckpt_path, so the same command again continues the run.
  ResumeCheckpoint           a callback that writes <checkpoint dir>/resume-epochNNNN.ckpt at the end of an epoch
                             when 15 minutes have passed since its last save, and when Ctrl+C asks to stop: the first
                             Ctrl+C lets the epoch finish, saves and stops; a second one stops at once. It carries
                             the random-number state, so a run stopped at an epoch end continues as if it had never
                             stopped, and it puts the EMA weights back (ChronoSync's and M2PDE's own
                             on_load_checkpoint runs before their EMA exists, so a plain resume restarts the EMA).
  move_aside(folder)         --fresh: renames the old run's folder instead of deleting it.
Evaluation (chronosync/evaluate.py, baselines/evaluate_baseline.py):
  PartialResults             keeps the finished trajectories in <output>.partial (saved after a batch, at most
                             once a minute).
"""

import gc
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from pytorch_lightning.callbacks import Checkpoint


def _rng_state():
    # Tensors, numbers, strings and lists only: this state ends up in every checkpoint (last.ckpt too), and
    # the authors' loaders read checkpoints with torch.load's default weights_only=True.
    n = np.random.get_state()
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": [n[0], n[1].tolist(), *n[2:]],
            "python": random.getstate()}


def _set_rng_state(s):
    torch.set_rng_state(s["torch"])
    if s["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    n = s["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    random.setstate(s["python"])


class ResumeCheckpoint(Checkpoint):
    """Saves resume-epochNNNN.ckpt at epoch ends: every `every` seconds, and when Ctrl+C asks to stop.

    As a Checkpoint callback it runs after the module's own on_train_epoch_end, so the file holds the whole epoch.
    Each save is a new file and the older ones are then removed: on Windows Lightning would overwrite an existing
    file in place (so a crash mid-save would spoil it), and OneDrive may keep a file open while it uploads it.
    """
    every = 15 * 60

    def __init__(self, ckpt_path=None, settings=None):
        self.ckpt_path = ckpt_path      # where this run starts from (None: epoch 0)
        self.settings = settings or {}  # kept in the checkpoint, so a later run can see how this one was run
        self.stop = self.saving = False
        self._ema = None

    def state_dict(self):
        return {**_rng_state(), "settings": self.settings}

    def load_state_dict(self, state):
        _set_rng_state(state)

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        self._ema = checkpoint.get("ema_state_dict")

    def on_train_start(self, trainer, pl_module):
        shadow = getattr(getattr(pl_module, "ema", None), "shadow", None)  # the authors' EMA class
        if self._ema is not None and shadow is not None:
            with torch.no_grad():
                for dst, src in zip(shadow, self._ema, strict=True):
                    dst.copy_(src)
            print("[resume] EMA weights restored from the checkpoint")
        self._ema = None
        self._last = time.monotonic()
        signal.signal(signal.SIGINT, self._ctrl_c)  # Lightning puts the usual handler back when fit() ends

    def _ctrl_c(self, signum, frame):
        if self.stop and not self.saving:
            raise KeyboardInterrupt  # second Ctrl+C: stop now; the last saved checkpoint stays
        self.stop = True
        print("\n[resume] Ctrl+C: this epoch finishes, then the run saves and stops. "
              "Ctrl+C again stops at once and loses the work since the last save.", flush=True)

    def on_train_epoch_end(self, trainer, pl_module):
        if not (self.stop or time.monotonic() - self._last >= self.every):
            return
        folder = trainer.checkpoint_callback.dirpath
        path = os.path.join(folder, f"resume-epoch{trainer.current_epoch:04d}.ckpt")
        self.saving = True
        try:
            trainer.save_checkpoint(path, weights_only=False)
        finally:
            self.saving = False
        self.cleanup(folder, keep=os.path.basename(path))
        self._last = time.monotonic()
        if self.stop:
            print(f"[resume] saved {os.path.relpath(path)} after epoch {trainer.current_epoch}. "
                  "Run the same command again to continue.", flush=True)
            raise KeyboardInterrupt  # Lightning shuts down cleanly and exits; nothing after fit() runs

    @staticmethod
    def cleanup(folder, keep=None):
        """Removes the resume-epoch*.ckpt files except `keep` (all of them once the final last.ckpt is written)."""
        for p in Path(folder).glob("resume-epoch*.ckpt"):
            if p.name != keep:
                try:
                    os.remove(p)
                except OSError:  # still open elsewhere (e.g. OneDrive uploading it): removed after the next save
                    pass


def newest_checkpoint(folder):
    """The checkpoint under `folder` (any depth) with the most optimizer steps, as (path, info), or (None, {}).

    info holds 'step', 'epoch' and the 'settings' a ResumeCheckpoint stored (empty for older files). File names
    don't tell which is newest: a run that started over writes last-v1.ckpt next to an older last.ckpt. Ties go
    to the later epoch, then to resume-epoch*.ckpt, then to last*.ckpt.
    """
    best = None
    for p in Path(folder).rglob("*.ckpt") if os.path.isdir(folder) else []:
        try:
            ck = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
            info = {"step": ck["global_step"], "epoch": ck["epoch"],
                    "settings": ck.get("callbacks", {}).get(ResumeCheckpoint.__qualname__, {}).get("settings", {})}
            del ck
        except Exception as e:  # e.g. a file cut short by a crash: use another one
            print(f"[resume] skipping {p}: cannot read it ({type(e).__name__}: {e})")
            continue
        key = (info["step"], info["epoch"], p.name.startswith("resume"), p.name.startswith("last"))
        if best is None or key > best[0]:
            best = (key, str(p), info)
    gc.collect()  # releases the memory-mapped files, which Windows keeps locked while mapped
    return (best[1], best[2]) if best else (None, {})


def move_aside(folder):
    """--fresh: rename the old run's folder to <folder>_old_<date-time>; nothing is deleted."""
    if os.path.isdir(folder):
        dst = f"{os.path.normpath(folder)}_old_{time.strftime('%Y%m%d-%H%M%S')}"
        os.rename(folder, dst)
        print(f"[resume] --fresh: the old run's files are now in {dst}")


class PartialResults:
    """An evaluation's finished batches, kept in <out>.partial so a stopped run continues where it stopped.

    The file is used only if the settings and the input files (size and modification time) are unchanged. The
    random-number state is saved with it, so the continued run gives what an uninterrupted one would. It is
    rewritten at most every `every` seconds, which also keeps OneDrive from holding it open between saves.
    """
    every = 60

    def __init__(self, out, args, files):
        self.path = out + ".partial"
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        settings = sorted((k, v) for k, v in vars(args).items() if k != "out")
        self.key = repr((settings, [(f, os.path.getsize(f), os.path.getmtime(f)) for f in files]))
        self._last = time.monotonic()

    def load(self):
        """(index of the next trajectory, U predictions so far, V predictions so far)."""
        if not os.path.exists(self.path):
            return 0, [], []
        d = torch.load(self.path)
        if d["key"] != self.key:
            print(f"[resume] {self.path} came from other settings or files: starting from trajectory 0")
            return 0, [], []
        _set_rng_state(d["rng"])
        print(f"[resume] {d['next']} trajectories were already done ({self.path}): continuing after them")
        return d["next"], d["U"], d["V"]

    def save(self, nxt, preds_u, preds_v):
        if time.monotonic() - self._last < self.every:
            return
        self._last = time.monotonic()
        tmp = self.path + ".tmp"
        torch.save({"key": self.key, "next": nxt, "U": preds_u, "V": preds_v, "rng": _rng_state()}, tmp)
        os.replace(tmp, self.path)

    def clear(self):
        if os.path.exists(self.path):
            os.remove(self.path)
