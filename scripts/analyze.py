"""Pre-registered analysis: results/final/*.json and results/bench.json -> results/summary.{json,md}.
Per task, ratio = geometric mean test nRMSE of mingru / gru (< 1 = minGRU better), Welch on log nRMSE.
Confirmatory family (Holm over 3 one-sided non-inferiority tests; H0: ratio >= 1.15): mackey_glass, lorenz, narma10. A task is 'non-inferior' if Holm p < 0.05.
The one-sided 95% upper bound of the ratio is reported (the 'upper 95% bound' of the queue's wording).
Speed (confirmatory, one test): ratio gru / mingru of the median seconds per training step (batch 32, window 100, results/bench.json, 20 repetitions of 50 steps, run alone on the GPU);
bootstrap over repetitions (10 000) for the ratio of medians; 'at least 5x' supported if the lower 95% limit >= 5, refuted if the upper limit < 5, otherwise inconclusive.
Joint H1 (supported only if all three tasks are non-inferior AND the speed claim is supported). Exploratory (uncorrected): two-sided difference tests, window 1000 speed, seconds per final run, tuning summaries, diverged runs (scored 1.0)."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA, NI = 0.05, math.log(1.15)
TASKS = ["mackey_glass", "lorenz", "narma10"]
TR, BA = "mingru", "gru"


def load(task, arm, key="test_nrmse"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{task}_{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    la, lb = np.log(a), np.log(b)
    na, nb = len(la), len(lb)
    va, vb = la.var(ddof=1), lb.var(ddof=1)
    diff = la.mean() - lb.mean()
    se = math.sqrt(va / na + vb / nb)
    df = se ** 4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc, t1 = stats.t.ppf(1 - ALPHA / 2, df), stats.t.ppf(1 - ALPHA, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return {"ratio": math.exp(diff), "ratio_ci95": [math.exp(diff - tc * se), math.exp(diff + tc * se)], "upper95_onesided": math.exp(diff + t1 * se),
            "cohens_d": diff / sp, "p_two": 2 * stats.t.sf(abs(diff / se), df), "p_ni": stats.t.cdf((diff - NI) / se, df)}


def speed(bench, w, rng):
    g, m = np.array(bench[f"gru_w{w}"]), np.array(bench[f"mingru_w{w}"])
    est = np.median(g) / np.median(m)
    bs = [np.median(rng.choice(g, len(g))) / np.median(rng.choice(m, len(m))) for _ in range(10000)]
    return float(est), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    rng = np.random.default_rng(20261294)
    out = {"tasks": {}, "speed": {}}
    L = ["| Task | Arm | n | test nRMSE median [min, max] | geometric mean | Diverged | Train s / run | Tuning: best val / median val (12 trials), trials with a diverged seed |", "|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        for a in (BA, TR):
            x = load(t, a); dv = int(load(t, a, "diverged").sum()); secs = load(t, a, "train_seconds").mean()
            tr = [json.loads(p.read_text(encoding="utf-8")) for p in (RES / "tune").glob(f"{t}_{a}_trial*.json")]
            tu = (min(v["val_nrmse"] for v in tr), float(np.median([v["val_nrmse"] for v in tr])), int(sum(v["diverged"] for v in tr)))
            out.setdefault("cells", {})[f"{t}_{a}"] = {"median": float(np.median(x)), "gmean": float(np.exp(np.log(x).mean())), "diverged": dv, "seconds": float(secs), "params": int(load(t, a, "params")[0])}
            L.append(f"| {t} | {a} | {len(x)} | {np.median(x):.4f} [{x.min():.4f}, {x.max():.4f}] | {np.exp(np.log(x).mean()):.4f} | {dv} | {secs:.0f} | {tu[0]:.4f} / {tu[1]:.4f}, {tu[2]} |")
    res = {t: compare(load(t, TR), load(t, BA)) for t in TASKS}
    adj = holm(np.array([res[t]["p_ni"] for t in TASKS]))
    L += ["", f"Ratio of test nRMSE mingru / gru (geometric mean; < 1 = minGRU better); confirmatory non-inferiority H0: ratio >= 1.15 (one-sided Welch on log nRMSE, Holm over {len(TASKS)})", "",
          "| Task | ratio (95% CI) | one-sided 95% upper bound | Cohen's d | p (non-inferiority, raw) | p (Holm) | non-inferior | p (two-sided, exploratory) |", "|---|---|---|---|---|---|---|---|"]
    nni = 0
    for t, ph in zip(TASKS, adj):
        r = res[t]; r["p_holm"] = float(ph); r["non_inferior"] = bool(ph < ALPHA); nni += r["non_inferior"]; out["tasks"][t] = r
        L.append(f"| {t} | {r['ratio']:.3f} [{r['ratio_ci95'][0]:.3f}, {r['ratio_ci95'][1]:.3f}] | {r['upper95_onesided']:.3f} | {r['cohens_d']:+.2f} | {r['p_ni']:.4f} | {ph:.4f} | {'yes' if r['non_inferior'] else 'no'} | {r['p_two']:.4f} |")
    bench = json.loads((RES / "bench.json").read_text(encoding="utf-8"))
    L += ["", "Speed: seconds per training step (batch 32, AdamW, clipping), median of 20 repetitions of 50 steps; ratio gru / mingru (> 1 = minGRU faster); bootstrap over repetitions", "",
          "| Window | gru ms/step | mingru ms/step | ratio gru / mingru (95% CI) | role |", "|---|---|---|---|---|"]
    for w, role in ((100, "confirmatory (the window used in training)"), (1000, "exploratory")):
        est, ci = speed(bench, w, rng)
        out["speed"][str(w)] = {"ratio": est, "ci95": ci, "gru_ms": 1000 * float(np.median(bench[f"gru_w{w}"])), "mingru_ms": 1000 * float(np.median(bench[f"mingru_w{w}"]))}
        L.append(f"| {w} | {out['speed'][str(w)]['gru_ms']:.2f} | {out['speed'][str(w)]['mingru_ms']:.2f} | {est:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {role} |")
    s100 = out["speed"]["100"]
    sp = "supported" if s100["ci95"][0] >= 5 else ("refuted" if s100["ci95"][1] < 5 else "inconclusive")
    out["speed_5x"] = sp
    out["H1"] = "supported" if (nni == len(TASKS) and sp == "supported") else "not supported"
    L += ["", f"Non-inferior on {nni} of {len(TASKS)} tasks; speed claim (at least 5x at window 100): **{sp}**; joint H1: **{out['H1']}**"]
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
