"""Train the FNO-AR-Joint oracle (paper App. D.3, G.3, Table 12) so that inference_FNOARJoint.py can load it.

The released baselines/fno_ar_joint/train.py trains a different, non-autoregressive model whose checkpoint
load_fno_ar_joint() rejects; this script replaces it. Model: the FNOARJoint FNO1D from inference_FNOARJoint.py
(width 128, 4 Fourier layers, 16 modes, x coordinate channel, 4x output projection). It reads the previous
F_h = W frames of [U, V] and predicts the next W frames. Training: MSE on normalised fields, pushforward with
probability 0.5 (the first predicted block is detached and used as the history for the second), AdamW lr 1e-3,
weight decay 1e-4, cosine schedule, effective batch 32, bf16-mixed, EMA 0.999.

Run from chronosync/:
    python -m baselines.fno_ar_joint.train_ar --case fhn
    python -m baselines.fno_ar_joint.train_ar --case burgers
A stopped run continues from its newest checkpoint when the same command runs again (resume.py); Ctrl+C once
saves at the end of the epoch and stops. --fresh starts again from epoch 0 (the old folder is renamed).
"""

import argparse
import math
import os
from pathlib import Path

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset, random_split

from baselines.fno_ar_joint.inference_FNOARJoint import FNOARJoint
from resume import ResumeCheckpoint, move_aside, newest_checkpoint

CASES = {
    "fhn": dict(data="data/FHN_dataset_uv_joint_train.pt", W=16, out="checkpoints/fno_ar_joint/fhn"),
    "burgers": dict(data="data/burger_dataset_uv_joint_train_10000.pt", W=50, out="checkpoints/fno_ar_joint/burgers"),
}
ARCH = dict(n_fields=2, width=128, modes_x=16, n_layers=4, add_grid=True)


class Windows(Dataset):
    """One random window of 3W frames per trajectory per epoch (history, block 1, block 2)."""

    def __init__(self, path, W, mu, sd):
        d = torch.load(path, map_location="cpu", mmap=True)
        self.U, self.V, self.W, self.mu, self.sd = d["U"], d["V"], W, mu, sd
        if self.U.shape[1] < 3 * W:
            raise ValueError(f"need at least {3 * W} frames, file has {self.U.shape[1]}")

    def __len__(self):
        return self.U.shape[0]

    def __getitem__(self, i):
        t0 = torch.randint(0, self.U.shape[1] - 3 * self.W + 1, ()).item()
        x = torch.stack([self.U[i, t0:t0 + 3 * self.W], self.V[i, t0:t0 + 3 * self.W]]).float()
        return (x - self.mu[0]) / self.sd[0]  # [2, 3W, X]


def field_stats(path):
    """Per-field mean/std over the whole file, in chunks so a 10 GB file never sits in RAM as float64."""
    d = torch.load(path, map_location="cpu", mmap=True)
    mu, sd = [], []
    for k in ("U", "V"):
        n, s1, s2 = 0, 0.0, 0.0
        for i in range(0, d[k].shape[0], 256):
            x = d[k][i:i + 256].double()
            n, s1, s2 = n + x.numel(), s1 + x.sum().item(), s2 + (x * x).sum().item()
        mu.append(s1 / n)
        sd.append(math.sqrt(max(s2 / n - (s1 / n) ** 2, 0.0)))
    return torch.tensor(mu).float().view(1, 2, 1, 1), torch.tensor(sd).float().view(1, 2, 1, 1)


class FNOARModule(pl.LightningModule):
    def __init__(self, W, mu, sd, pushforward_prob=0.5, lr=1e-3, wd=1e-4, ema_decay=0.999):
        super().__init__()
        self.model = FNOARJoint(F_hist=W, k_bundle=W, **ARCH)
        self.W, self.mu_out, self.sd_out = W, mu, sd
        self.pf, self.lr, self.wd, self.ema_decay = pushforward_prob, lr, wd, ema_decay
        self.ema = [p.detach().clone() for p in self.model.parameters() if p.requires_grad]

    def _loss(self, x, pushforward):
        W = self.W
        hist, target = x[:, :, :W], x[:, :, W:2 * W]
        if pushforward:
            with torch.no_grad():
                hist = self.model(hist).detach()
            target = x[:, :, 2 * W:3 * W]
        return F.mse_loss(self.model(hist).float(), target.float())

    def training_step(self, x, _):
        loss = self._loss(x, pushforward=torch.rand(()).item() < self.pf)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, x, _):
        self.log("val_loss", self._loss(x, pushforward=False), prog_bar=True)

    def on_train_batch_end(self, *_):
        with torch.no_grad():
            params = [p for p in self.model.parameters() if p.requires_grad]
            for e, p in zip(self.ema, params):
                e.mul_(self.ema_decay).add_(p.detach().to(e.device), alpha=1 - self.ema_decay)

    def on_fit_start(self):
        self.ema = [e.to(self.device) for e in self.ema]

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        total = self.trainer.max_epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.5 * (1 + math.cos(math.pi * min(e, total) / total)))
        return [opt], [{"scheduler": sched, "interval": "epoch"}]

    def on_save_checkpoint(self, ckpt):  # the keys load_fno_ar_joint() requires
        ckpt["model_type"] = "fno_ar_joint"
        ckpt["ar_params"] = dict(F_hist=self.W, k_bundle=self.W, pushforward_prob=self.pf, cond_noise_std=0.0)
        ckpt["fno_arch_hparams"] = dict(ARCH)
        ckpt["mu_out"], ckpt["sd_out"] = self.mu_out.cpu(), self.sd_out.cpu()
        ckpt["ema_state_dict"] = [e.detach().cpu() for e in self.ema]

    def on_load_checkpoint(self, ckpt):
        if "ema_state_dict" in ckpt:
            self.ema = [e.clone() for e in ckpt["ema_state_dict"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), default="fhn")
    ap.add_argument("--data", default=None, help="override the joint training file")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="batch x accum = 32 in the paper")
    ap.add_argument("--resume", default=None, help="checkpoint to continue from; default: the newest in the output folder")
    ap.add_argument("--fresh", action="store_true", help="start again from epoch 0; the old folder is renamed, not deleted")
    args = ap.parse_args()
    c = CASES[args.case]
    data = args.data or c["data"]
    out = Path(c["out"])
    if args.fresh:
        move_aside(out)
    ckpt, info = (args.resume, {}) if args.resume else newest_checkpoint(out)
    if info.get("epoch", -1) >= args.epochs:
        print(f"already finished: {ckpt} is at epoch {info['epoch']} of {args.epochs}. "
              "Nothing to do; add --fresh to train it again from epoch 0.")
        return
    print(f"continuing from {ckpt}" + (f" (epoch {info['epoch']}, step {info['step']})" if info else "")
          if ckpt else f"no checkpoint in {out} yet: starting at epoch 0")
    pl.seed_everything(123)

    mu, sd = field_stats(data)
    print(f"data {data}: mu {mu.flatten().tolist()} sd {sd.flatten().tolist()}  W={c['W']}")
    ds = Windows(data, c["W"], mu, sd)
    n_val = max(1, int(0.05 * len(ds)))
    tr, va = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(123))
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    dl_va = DataLoader(va, batch_size=args.batch, num_workers=0)

    module = FNOARModule(c["W"], mu, sd)
    print(f"FNOARJoint params: {sum(p.numel() for p in module.model.parameters()):,}")
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        max_epochs=args.epochs, accumulate_grad_batches=args.accum, gradient_clip_val=1.0,
        default_root_dir=str(out), log_every_n_steps=10,
        callbacks=[ModelCheckpoint(dirpath=str(out), filename="fno-{epoch:04d}", every_n_epochs=50, save_top_k=-1),
                   LearningRateMonitor("epoch"), ResumeCheckpoint(ckpt)],
    )
    trainer.fit(module, dl_tr, dl_va, ckpt_path=ckpt, weights_only=False)
    os.makedirs(out, exist_ok=True)
    trainer.save_checkpoint(str(out / "last.ckpt"))
    ResumeCheckpoint.cleanup(out)
    print(f"saved {out / 'last.ckpt'}")


if __name__ == "__main__":
    main()
