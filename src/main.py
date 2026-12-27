"""E000074 training entry point: calibration of alternative heads (dense, ternary dense, WHT, ternary WHT) on a shared full-precision CNN trunk, CIFAR-10.

python -m src.main --stage smoke                    # 2 epochs per cell, one untuned configuration
python -m src.main --stage tune  [--arm A] [--reg R]  # random search per cell: own draws, mean validation accuracy over the tuning seeds
python -m src.main --stage final [--arm A] [--reg R]  # 10 seeds per cell: train 45k, calibration partition 5k, test 10k
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import Net

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"


def key(arm, reg):
    return f"{arm}_{reg}"


def sample_trials(arm, reg):
    """INDEPENDENT draws: every (precision, regulariser) cell has its own random stream."""
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(key(arm, reg).encode())])
    keys = list(SPACE["space"])
    u = rng.uniform(size=(SPACE["n_trials"], len(keys)))
    out = []
    for i in range(SPACE["n_trials"]):
        cfg = {}
        for j, k in enumerate(keys):
            lo, hi = SPACE["space"][k]
            cfg[k] = float(math.exp(math.log(lo) + u[i, j] * (math.log(hi) - math.log(lo))))
        out.append(cfg)
    return out


@torch.no_grad()
def logits_of(model, x):
    model.eval()
    outs = []
    for k in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs.append(model(x[k:k + 1000]).float())
    return torch.cat(outs)


def accuracy(lg, y):
    return 100.0 * (lg.argmax(1) == y).float().mean().item()


def calib_metrics(lg, y, bins):
    """Equal-mass ECE (15 bins, in percentage points), NLL (nats), Brier (sum over the 10 classes)."""
    p = lg.softmax(1)
    conf, pred = p.max(1)
    correct = (pred == y).float()
    order = conf.argsort()
    ece = 0.0
    for idx in torch.tensor_split(order, bins):
        if len(idx):
            ece += len(idx) / len(y) * abs(correct[idx].mean().item() - conf[idx].mean().item())
    nll = F.cross_entropy(lg, y).item()
    brier = ((p - F.one_hot(y, 10).float()) ** 2).sum(1).mean().item()
    return {"ece": 100.0 * ece, "nll": nll, "brier": brier}


def fit_temperature(lg, y):
    logt = torch.zeros(1, device=lg.device, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad(); l = F.cross_entropy(lg / logt.exp(), y); l.backward(); return l
    opt.step(closure)
    return float(logt.exp().item())


def train_one(arm, reg, cfg, seed, epochs, d, eval_on):
    """eval_on: 'val' (accuracy on the fixed 5k hold-out) or 'test' (accuracy and calibration on the 10k test set; hold-out used to fit the temperature)."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    x0, y0 = d["train"]
    perm = torch.randperm(50000, generator=torch.Generator().manual_seed(12345)).to(DEV)
    xva, yva = x0[perm[45000:]], y0[perm[45000:]]
    xtr, ytr = x0[perm[:45000]], y0[perm[:45000]]
    model = Net(arm, cfg["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = SPACE["batch_size"]
    steps = epochs * (len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    t0 = time.monotonic()
    diverged = False
    for ep in range(epochs):
        model.train()
        perm_e = torch.randperm(len(xtr), device=DEV, generator=gen)
        for k in range(len(xtr) // bs):
            idx = perm_e[k * bs:(k + 1) * bs]
            xb = data.augment(xtr[idx], gen, "std")
            yb = ytr[idx]
            if reg == "mixup":
                lam = float(np.random.beta(SPACE["mixup_alpha"], SPACE["mixup_alpha"]))
                pm = torch.randperm(bs, device=DEV, generator=gen)
                xb = lam * xb + (1 - lam) * xb[pm]
            xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
            out = out.float()
            if reg == "mixup":
                loss = lam * F.cross_entropy(out, yb) + (1 - lam) * F.cross_entropy(out, yb[pm])
            elif reg == "ls":
                loss = F.cross_entropy(out, yb, label_smoothing=SPACE["ls_eps"])
            else:
                loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
        if not math.isfinite(loss.item()):
            diverged = True
            break
    torch.cuda.synchronize()
    train_s = time.monotonic() - t0
    res = {"train_seconds": train_s, "diverged": diverged, "final_loss": float(loss.item())}
    if diverged:
        res["acc"] = 10.0
        return res
    if eval_on == "val":
        res["acc"] = accuracy(logits_of(model, xva), yva)
        return res
    xte, yte = d["test"]
    lt, lc = logits_of(model, xte), logits_of(model, xva)
    res["acc"] = accuracy(lt, yte)
    res["train_acc"] = accuracy(logits_of(model, xtr[:5000]), ytr[:5000])
    res.update(calib_metrics(lt, yte, SPACE["ece_bins"]))
    T = fit_temperature(lc, yva)
    ts = calib_metrics(lt / T, yte, SPACE["ece_bins"])
    res.update({"temperature": T, "ece_ts": ts["ece"], "nll_ts": ts["nll"], "brier_ts": ts["brier"]})
    return res


def tune_trial(arm, reg, cfg, d):
    rs = [train_one(arm, reg, cfg, sd, SPACE["epochs_tune"], d, "val") for sd in SPACE["tune_seeds"]]
    return {"acc": float(np.mean([r["acc"] for r in rs])), "acc_by_seed": [r["acc"] for r in rs], "train_seconds": float(sum(r["train_seconds"] for r in rs)),
            "diverged": any(r["diverged"] for r in rs)}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("acc", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=SPACE["precisions"])
    ap.add_argument("--reg", choices=SPACE["regs"])
    a = ap.parse_args()
    arms = [a.arm] if a.arm else SPACE["precisions"]
    regs = [a.reg] if a.reg else SPACE["regs"]
    (RES / "tune").mkdir(parents=True, exist_ok=True); (RES / "final").mkdir(parents=True, exist_ok=True)
    d = data.load(DEV)
    for reg in regs:
        for arm in arms:
            k = key(arm, reg)
            if a.stage == "smoke":
                cfg = {"lr": 3e-3, "weight_decay": 1e-3, "head_init_mult": 1.0}
                r = run_logged(f"smoke-{k}", lambda: train_one(arm, reg, cfg, 0, 2, d, "test"))
                print(k, r, flush=True)
            elif a.stage == "tune":
                for i, cfg in enumerate(sample_trials(arm, reg)):
                    out = RES / "tune" / f"{k}_trial{i:02d}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"tune-{k}-t{i}", lambda: tune_trial(arm, reg, cfg, d))
                    out.write_text(json.dumps({"arm": arm, "reg": reg, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print("tuned", k, flush=True)
            else:
                ts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{k}_trial*.json"))]
                best = max(ts, key=lambda t: t["acc"])
                cfg = best["cfg"]
                (ROOT / "configs" / f"best_{k}.yaml").write_text(yaml.safe_dump({"arm": arm, "reg": reg, "val_acc": best["acc"],
                    "median_val_acc": float(np.median([t["acc"] for t in ts])), **cfg}), encoding="utf-8")
                for seed in SPACE["final_seeds"]:
                    out = RES / "final" / f"{k}_seed{seed}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"final-{k}-s{seed}", lambda: train_one(arm, reg, cfg, seed, SPACE["epochs_final"], d, "test"))
                    out.write_text(json.dumps({"arm": arm, "reg": reg, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print("final", k, flush=True)


if __name__ == "__main__":
    main()
