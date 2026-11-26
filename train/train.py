"""Train the VAYU stepper.

Stage A: one-step training.  Stage B: rollout curriculum (backprop through K = 2, 4, 8 days) so errors don't compound.
Losses: latitude-weighted MSE on anomalies, physical-rain MSE with heavy-rain emphasis, heavy-rain BCE head,
and a shock-Lipschitz penalty (a small blob added to the last input day may not be amplified).

  python -m train.train --split dev   --out runs/dev                     # full schedule (GPU recommended)
  python -m train.train --split dev   --out runs/smoke --quick           # few minutes on CPU, checks the pipeline
  python -m train.train --split final --out runs/final --export          # writes weights/twin.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monsoon_r1 import contract as C
from monsoon_r1.stats import _doy_index

from monsoonverse.calendar import slot_sincos
from monsoonverse.net import VayuNet, static_features
from monsoonverse.transforms import LOG_TP_MAX, fwd_np
from train.data import REPO, WEIGHTS, cache_dir, config, load_cache, to_date, year_mask

CH_W = torch.tensor([1.0, 1.5, 1.0, 1.0, 1.0, 1.0])
HEAVY = 10.0


# ---- data ---------------------------------------------------------------------------------------------------
class Data:
    """All tensors live on the training device (~0.5 GB)."""

    def __init__(self, split: str, device):
        cfg = config()
        data, dates, static = load_cache()
        self.clim = np.load(cache_dir() / "clim_dev.npy") if split == "dev" else np.load(WEIGHTS / "climatology.npy")
        train_years = cfg["splits"][split]["train"]
        val_years = cfg["splits"]["dev"]["val"] if split == "dev" else cfg["splits"]["final"]["calib"]
        slots = np.array([_doy_index(to_date(d)) for d in dates])
        fclim = fwd_np(self.clim)
        anom_raw = fwd_np(data) - fclim[slots]
        tr = year_mask(dates, train_years)
        self.sigma = np.maximum(anom_raw[tr].std(axis=0), 1e-3).astype("f4")
        anom = np.clip(anom_raw / self.sigma, -6, 6).astype("f4")
        del anom_raw                                                                # free ~170 MB
        self.fclim_mean = fclim.mean(axis=(0, 2, 3)).astype("f4")
        self.fclim_std = fclim.std(axis=(0, 2, 3)).astype("f4")
        fclim_n = (fclim - self.fclim_mean[None, :, None, None]) / self.fclim_std[None, :, None, None]
        sc = np.array([slot_sincos(s) for s in range(366)], "f4")

        self.device = device
        self.anom = torch.from_numpy(anom).to(device)
        self.tp = torch.from_numpy(data[:, 1].copy()).to(device)
        self.slots = torch.from_numpy(slots).to(device)
        self.fclim_tp = torch.from_numpy(fclim[:, 1].copy()).to(device)            # [366,H,W]
        self.fclim_n = torch.from_numpy(fclim_n.astype("f4")).to(device)
        self.sc = torch.from_numpy(sc).to(device)
        self.sigma_t = torch.from_numpy(self.sigma).to(device)
        self.static = static_features(static[0], static[1], C.LAT, C.LON)
        self.dates = dates
        self.train_years, self.val_years = train_years, val_years
        lw = torch.from_numpy(C.lat_weights().astype("f4"))
        self.latw = lw[:, None].expand(32, 36).to(device)

    def starts(self, years, k: int) -> np.ndarray:
        """Indices t (last input day) whose whole window t-2..t+k lies inside `years`."""
        n = len(self.dates)
        m = year_mask(self.dates, years)
        ok = np.zeros(n, bool)
        idx = np.arange(2, n - k)
        ok[idx] = m[idx - 2] & m[idx + k]
        return np.where(ok)[0]

    def batch(self, t: torch.Tensor, k: int):
        t = t.to(self.device)
        a3 = torch.stack([self.anom[t - 2], self.anom[t - 1], self.anom[t]], 1).flatten(1, 2)   # [B,18,H,W]
        fut = t[:, None] + torch.arange(1, k + 1, device=self.device)[None]                       # [B,K]
        s = self.slots[fut]
        return a3, self.fclim_n[s], self.sc[s], self.anom[fut], self.tp[fut], s


# ---- losses -------------------------------------------------------------------------------------------------
def losses(d: Data, pred, logits, tgt, tp_true, slots, step_w):
    """pred/tgt [B,K,6,H,W]; logits/tp_true [B,K,H,W]; step_w [K]."""
    w = d.latw[None, None]
    cw = CH_W.to(pred.device)[None, None, :, None, None]
    l_pix = ((pred - tgt) ** 2 * cw * w[:, :, None]).mean(dim=(2, 3, 4))                      # [B,K]
    y_tp = d.fclim_tp[slots] + d.sigma_t[1] * pred[:, :, 1]
    tp_pred = torch.expm1(y_tp.clamp(0.0, LOG_TP_MAX))
    heavy = (tp_true > HEAVY).float()
    l_tp = (((tp_pred - tp_true) / 7.55) ** 2 * (1 + 2 * heavy) * w).mean(dim=(2, 3))
    pos = heavy.mean().clamp(1e-3, 0.5)
    l_rain = F.binary_cross_entropy_with_logits(logits, heavy, pos_weight=(1 - pos) / pos, reduction="none").mean(dim=(2, 3))
    sw = step_w.to(pred.device)[None]
    total = ((l_pix + 0.3 * l_tp + 0.05 * l_rain) * sw).sum(1).mean() / sw.sum()
    with torch.no_grad():
        parts = {"pix": float((l_pix * sw).sum(1).mean() / sw.sum()), "tp": float(l_tp.mean()), "rain": float(l_rain.mean())}
    return total, parts


def shock_penalty(net, a3, climn, sc):
    """A random Gaussian blob on 1-2 channels of the last input day must not come out amplified after one step."""
    b, _, h, w = a3.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=a3.device), torch.arange(w, device=a3.device), indexing="ij")
    cy = torch.randint(0, h, (b, 1, 1), device=a3.device); cx = torch.randint(0, w, (b, 1, 1), device=a3.device)
    sig = 1.5 + 2.5 * torch.rand(b, 1, 1, device=a3.device)
    amp = (0.5 + 1.5 * torch.rand(b, 1, 1, device=a3.device)) * torch.where(torch.rand(b, 1, 1, device=a3.device) < 0.5, -1.0, 1.0)
    blob = amp * torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig ** 2))                # [B,H,W]
    delta = torch.zeros_like(a3)
    ch = 12 + torch.randint(0, 6, (b,), device=a3.device)
    delta[torch.arange(b), ch] = blob
    base, _ = net.step(a3, climn, sc)
    pert, _ = net.step(a3 + delta, climn, sc)
    r = (pert - base).flatten(1).norm(dim=1)
    dn = delta.flatten(1).norm(dim=1)
    return (F.relu(r - dn) / dn).pow(2).mean()


# ---- training -----------------------------------------------------------------------------------------------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)


@torch.no_grad()
def validate(d: Data, net, k: int, max_batches: int = 40) -> float:
    net.eval()
    st = d.starts(d.val_years, k)
    st = st[:: max(1, len(st) // (max_batches * 32))]
    tot, n = 0.0, 0
    for i in range(0, len(st), 64):
        a3, climn, sc, tgt, tp, s = d.batch(torch.from_numpy(st[i:i + 64]), k)
        pred, lg = net.rollout(a3, climn, sc)
        l, _ = losses(d, pred, lg, tgt, tp, s, torch.ones(k))
        tot += float(l) * len(a3); n += len(a3)
    net.train()
    return tot / max(n, 1)


def run_stage(d: Data, net, ema, k: int, epochs: int, lr: float, args, label: str):
    starts = d.starts(d.train_years, k)
    per_epoch = len(starts) // args.batch
    if args.quick:
        per_epoch = min(per_epoch, 20)
    total = max(1, epochs * per_epoch)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
    step_w = torch.ones(k)
    for j in (3, 7):
        if j < k:
            step_w[j] = 2.0
    it, t0 = 0, time.time()
    for ep in range(epochs):
        perm = np.random.permutation(starts)[: per_epoch * args.batch]
        for i in range(per_epoch):
            a3, climn, sc, tgt, tp, s = d.batch(torch.from_numpy(perm[i * args.batch:(i + 1) * args.batch]), k)
            noise = torch.rand(a3.shape[0], 1, 1, 1, device=a3.device) * args.noise
            a3n = a3 + noise * torch.randn_like(a3)
            pred, lg = net.rollout(a3n, climn, sc)
            loss, parts = losses(d, pred, lg, tgt, tp, s, step_w)
            if args.lipschitz > 0 and it % 4 == 0:
                loss = loss + args.lipschitz * shock_penalty(net, a3, climn[:, 0], sc[:, 0])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); ema.update(net)
            it += 1
        val = validate(d, ema.model, k, 5 if args.quick else 40)
        print(f"[{label}] epoch {ep + 1}/{epochs}  loss {float(loss.detach()):.4f} (pix {parts['pix']:.4f} tp {parts['tp']:.4f} "
              f"rain {parts['rain']:.3f})  val {val:.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)


def save(path: Path, d: Data, ema_model, args, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"width": args.width, "blocks": args.blocks, "split": args.split}
    torch.save({"config": cfg, "state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
                "sigma": torch.from_numpy(d.sigma), "fclim_mean": torch.from_numpy(d.fclim_mean),
                "fclim_std": torch.from_numpy(d.fclim_std), **(extra or {})}, path)
    print("saved", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "final"], default="dev")
    ap.add_argument("--out", default="runs/dev")
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs-a", type=int, default=30)
    ap.add_argument("--rollout", default="2:6,4:6,8:4", help="K:epochs pairs for stage B")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--lipschitz", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline")
    ap.add_argument("--export", action="store_true", help="copy the final checkpoint to weights/twin.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
    print("device", device, flush=True)
    out = Path(args.out) if Path(args.out).is_absolute() else REPO / args.out
    d = Data(args.split, device)
    net = VayuNet(d.static, width=args.width, blocks=args.blocks).to(device)
    print(f"parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M", flush=True)
    ema = EMA(net)

    run_stage(d, net, ema, 1, args.epochs_a, args.lr, args, "A k=1")
    save(out / "twin_A.pt", d, ema.model, args)
    lr_b = [3e-4, 2e-4, 1e-4, 1e-4]
    for i, pair in enumerate(p for p in args.rollout.split(",") if p):
        k, ep = map(int, pair.split(":"))
        run_stage(d, net, ema, k, ep, lr_b[min(i, 3)], args, f"B k={k}")
        save(out / f"twin_K{k}.pt", d, ema.model, args)
    final = out / "twin.pt"
    save(final, d, ema.model, args)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    if args.export:
        WEIGHTS.mkdir(exist_ok=True)
        save(WEIGHTS / "twin.pt", d, ema.model, args)


if __name__ == "__main__":
    main()
