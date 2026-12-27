"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Arms (head variants on one shared full-precision CNN trunk): dense, dense_tern (absmean-ternary dense head), wht2 (ACDC-style Walsh-Hadamard head, full-precision diagonals), wht2_tern (ternary diagonals); 10 seeds each.
Calibration on the 10k test set as trained (no temperature scaling): ECE = equal-mass, 15 bins, in percentage points; NLL in nats; Brier summed over the 10 classes. Accuracy in %.
Confirmatory (Holm over 3): for X in {wht2, dense_tern, wht2_tern}: D_X = ECE(X) - ECE(dense) is EQUIVALENT to zero within +-1.0 point (two one-sided Welch-Satterthwaite tests, alpha 0.05; p = the larger one-sided p).
H1 = all three equivalences shown (Holm-adjusted p < 0.05).
Exploratory (uncorrected): ECE, NLL, Brier, accuracy and the temperature of every arm against dense with 95% CI, ECE after temperature scaling (fitted on the 5k calibration partition), train accuracy, direction of miscalibration, divergences."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
ARMS = SP["precisions"]
MARGIN = 1.0


def cell(arm, field):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[field] for p in sorted((RES / "final").glob(f"{arm}_none_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def diff(a, b):
    est = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"est": float(est), "se": se, "df": float(df), "ci95": [float(est - t95 * se), float(est + t95 * se)], "ci90": [float(est - t90 * se), float(est + t90 * se)]}


def tost(c, margin):
    return max(float(stats.t.sf((c["est"] + margin) / c["se"], c["df"])), float(stats.t.cdf((c["est"] - margin) / c["se"], c["df"])))


def fmt(c):
    return f"{c['est']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]"


def main():
    out = {"cells": {}, "confirmatory": {}, "exploratory": {}}
    L = ["Test set (10k), 10 seeds per arm, mean +- std. ECE in points (equal-mass, 15 bins), NLL in nats, Brier summed over classes; `ts` = after temperature scaling fitted on the 5k calibration partition (exploratory); Temp. > 1 means overconfident before scaling", "",
         "| Head | Acc. (%) | ECE | NLL | Brier | ECE ts | NLL ts | Train acc. | Temp. | Head params | s / run | Diverged | Tuning best val / median val |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    import sys; sys.path.insert(0, str(ROOT))
    try:
        from src.model import head_params
    except ImportError:   # torch missing (only in synthetic tests on the Windows host)
        head_params = lambda a: 'n/a'
    for a in ARMS:
        g = lambda f: cell(a, f)
        cfg = yaml.safe_load(open(ROOT / "configs" / f"best_{a}_none.yaml", encoding="utf-8"))
        out["cells"][a] = {f: [float(g(f).mean()), float(g(f).std(ddof=1))] for f in ("acc", "ece", "nll", "brier", "ece_ts", "nll_ts", "brier_ts", "train_acc", "temperature", "train_seconds")}
        out["cells"][a]["diverged"] = int(g("diverged").sum())
        m = lambda f, p=2: f"{g(f).mean():.{p}f} +- {g(f).std(ddof=1):.{p}f}"
        L.append(f"| {a} | {m('acc')} | {m('ece')} | {m('nll', 3)} | {m('brier', 3)} | {m('ece_ts')} | {m('nll_ts', 3)} | {g('train_acc').mean():.1f} | {g('temperature').mean():.2f} | {head_params(a)} | {g('train_seconds').mean():.0f} | {int(g('diverged').sum())} | {cfg['val_acc']:.2f} / {cfg['median_val_acc']:.2f} |")
    names = ["wht2", "dense_tern", "wht2_tern"]
    cs = {x: diff(cell(x, "ece"), cell("dense", "ece")) for x in names}
    ps = np.array([tost(cs[x], MARGIN) for x in names]); adj = holm(ps)
    L += ["", f"Confirmatory contrasts (Holm over 3): ECE(X) - ECE(dense) equivalent to 0 within +-{MARGIN} points (TOST)", "",
          "| Contrast | Estimate [95% CI] (points) | 90% CI | p (TOST) | p (Holm) | Equivalent? |", "|---|---|---|---|---|---|"]
    for x, p, ph in zip(names, ps, adj):
        c = cs[x]
        out["confirmatory"][x] = {**c, "p": float(p), "p_holm": float(ph), "equivalent": bool(ph < 0.05)}
        L.append(f"| ECE({x}) - ECE(dense) | {fmt(c)} | [{c['ci90'][0]:+.2f}, {c['ci90'][1]:+.2f}] | {p:.4g} | {ph:.4g} | {'yes' if ph < 0.05 else 'no'} |")
    h1 = bool(all(adj < 0.05)); out["h1"] = h1
    L += ["", "H1 (all three equivalences shown): " + ("**supported**" if h1 else "**not supported**"), "",
          "Exploratory (uncorrected): difference to `dense` in each metric, estimate [95% CI]", "", "| Head | acc | ece | nll | brier | ece_ts | temperature |", "|---|---|---|---|---|---|---|"]
    for x in names:
        row = {f: diff(cell(x, f), cell("dense", f)) for f in ("acc", "ece", "nll", "brier", "ece_ts", "temperature")}
        out["exploratory"][x] = {f: v["est"] for f, v in row.items()}
        L.append(f"| {x} | " + " | ".join(fmt(row[f]) for f in ("acc", "ece", "nll", "brier", "ece_ts", "temperature")) + " |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
