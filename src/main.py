"""E000094 training entry point (minGRU against a cuDNN GRU; r2 tuning protocol).

python -m src.main --stage tune  [--task T] [--arm A]
python -m src.main --stage final [--task T] [--arm A]
python -m src.main --stage bench          # timing of one training step, run alone on the GPU
python -m src.main --stage smoke
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import yaml

from . import runlog, tasks
from .models import GRUNet, MinGRUNet

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
ARMS = list(SPACE["arms"])
TASKS = SPACE["tasks"]
DEV = "cuda"
SPL = (tasks.TRAIN, tasks.VAL)


def _q(spec, u):
    lo, hi = spec["low"], spec["high"]
    return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))


def sample_trials(task, arm):
    names = SPACE["hyper"][arm]
    u = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(f"{task}|{arm}".encode())]).uniform(size=(SPACE["n_trials"], len(names)))
    return [{k: _q(SPACE["ranges"][k], row[i]) for i, k in enumerate(names)} for row in u]


def make_net(arm, din):
    return (GRUNet(din) if arm == "gru" else MinGRUNet(din)).to(DEV)


def load_seq(task, data_seed):
    u, y = tasks.load(task, data_seed)
    if data_seed is not None and not (np.isfinite(u).all() and np.isfinite(y).all()):
        u, y = tasks.load(task, data_seed + 50)          # fallback fixed in advance
    return u, y


def run_arm(task, arm, cfg, seed, data_seed=None):
    u, y = load_seq(task, data_seed)
    t0 = time.monotonic()
    torch.manual_seed(seed)
    net = make_net(arm, u.shape[1])
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps, bs, W = SPACE["steps"], SPACE["batch"], SPACE["window"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ut = torch.tensor(u, dtype=torch.float32, device=DEV)
    yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    for _ in range(steps):
        st = torch.randint(0, SPL[0] - W, (bs,), device=DEV, generator=g)
        idx = st[:, None] + torch.arange(W, device=DEV)[None]
        loss = ((net(ut[idx]) - yt[idx])[:, 20:] ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
        opt.step(); sched.step()
    with torch.no_grad():
        pred = (net(ut[None], mode="sequential") if arm == "mingru" else net(ut[None]))[0].cpu().numpy().astype(np.float64)
    dt = time.monotonic() - t0
    val = tasks.nrmse(pred[SPL[0]:SPL[1]], y[SPL[0]:SPL[1]])
    test = tasks.nrmse(pred[SPL[1]:], y[SPL[1]:])
    diverged = not (math.isfinite(val) and math.isfinite(test))
    if diverged:
        val, test = 1.0, 1.0
    return {"val_nrmse": val, "test_nrmse": test, "train_seconds": dt, "params": int(n_params), "diverged": diverged}


def tune_trial(task, arm, cfg):
    rs = [run_arm(task, arm, cfg, sd) for sd in SPACE["tune_seeds"]]
    return {"val_nrmse": float(np.mean([r["val_nrmse"] for r in rs])), "val_nrmse_by_seed": [r["val_nrmse"] for r in rs],
            "test_nrmse": float(np.mean([r["test_nrmse"] for r in rs])), "train_seconds": float(sum(r["train_seconds"] for r in rs)),
            "params": rs[0]["params"], "diverged": any(r["diverged"] for r in rs)}


def bench():
    B = SPACE["bench"]; out = {}
    for arm in ARMS:
        for W in B["windows"]:
            torch.manual_seed(0)
            net = make_net(arm, B["din"]); opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
            x = torch.randn(B["batch"], W, B["din"], device=DEV); y = torch.randn(B["batch"], W, device=DEV)

            def step():
                loss = ((net(x) - y) ** 2).mean(); opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            for _ in range(B["warmup_steps"]):
                step()
            torch.cuda.synchronize(); secs = []
            for _ in range(B["reps"]):
                t0 = time.perf_counter()
                for _ in range(B["steps_per_rep"]):
                    step()
                torch.cuda.synchronize(); secs.append((time.perf_counter() - t0) / B["steps_per_rep"])
            out[f"{arm}_w{W}"] = secs
            print("bench", arm, W, float(np.median(secs)), flush=True)
    (RES / "bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def smoke():
    torch.manual_seed(0)
    net = MinGRUNet(3).to(DEV); x = torch.randn(4, 100, 3, device=DEV)
    with torch.no_grad():
        a, b = net(x, "parallel"), net(x, "sequential")
    print("parallel vs sequential max abs diff", float((a - b).abs().max()), "(window 100)", flush=True)
    for task in TASKS:
        for arm in ARMS:
            cfg = sample_trials(task, arm)[0]
            print(task, arm, cfg, run_arm(task, arm, cfg, 0), flush=True)
    for task in TASKS:
        bad = [s for s in range(10) if not all(np.isfinite(a).all() for a in tasks.load(task, SPACE["final_data_seed_base"] + s))]
        print("non-finite final data seeds", task, bad, flush=True)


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
                      **{k: v for k, v in result.items() if k in ("test_nrmse", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "bench", "smoke"], required=True)
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--arm", choices=ARMS)
    args = ap.parse_args()
    task_list = [args.task] if args.task else list(TASKS)
    arms = [args.arm] if args.arm else ARMS
    (RES / "tune").mkdir(parents=True, exist_ok=True)
    (RES / "final").mkdir(parents=True, exist_ok=True)
    if args.stage == "smoke":
        smoke()
    elif args.stage == "bench":
        bench()
    elif args.stage == "tune":
        for task in task_list:
            for arm in arms:
                for i, cfg in enumerate(sample_trials(task, arm)):
                    out = RES / "tune" / f"{task}_{arm}_trial{i:02d}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"tune-{task}-{arm}-t{i}", lambda: tune_trial(task, arm, cfg))
                    out.write_text(json.dumps({"task": task, "arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(task, arm, i, cfg, r, flush=True)
    else:
        for task in task_list:
            for arm in arms:
                trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{task}_{arm}_trial*.json"))]
                best = min(trials, key=lambda t: t["val_nrmse"])
                cfg = best["cfg"]
                (ROOT / "configs" / f"best_{task}_{arm}.yaml").write_text(yaml.safe_dump({"task": task, "arm": arm, "val_nrmse": best["val_nrmse"], **cfg}), encoding="utf-8")
                for seed in SPACE["final_seeds"]:
                    out = RES / "final" / f"{task}_{arm}_seed{seed}.json"
                    if out.exists():
                        continue
                    ds = SPACE["final_data_seed_base"] + seed
                    r = run_logged(f"final-{task}-{arm}-s{seed}", lambda: run_arm(task, arm, cfg, seed, ds))
                    out.write_text(json.dumps({"task": task, "arm": arm, "seed": seed, "data_seed": ds, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(task, arm, seed, r, flush=True)


if __name__ == "__main__":
    main()
