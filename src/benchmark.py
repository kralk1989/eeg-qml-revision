"""Inference-cost benchmark, run identically on the workstation and on the Raspberry Pi 4.

Workstation:
  OMP_NUM_THREADS=1 python -m src.benchmark --cache scalp --save-models bench_models
      trains every model once on the stage-1 task, saves the models plus 200 test segments
      and 20 raw native-rate windows to bench_models/, and benchmarks them.
Raspberry Pi (copy the repository and bench_models/ to the Pi):
  OMP_NUM_THREADS=1 python -m src.benchmark --load-models bench_models

Each stage is timed separately for single-segment calls (warm-up, then N repeats):
  preprocess  band-pass + resample + re-reference of a raw 23.6 s window at its native rate
  features    10 x C handcrafted features
  transform   scaler / PCA / [0, pi] scaling
  model       kernel row (or circuit simulation) + decision
QSVM is timed three ways: closed-form Eq. (2), numpy statevector, and PennyLane default.qubit
(one compute-uncompute circuit per support vector). Results: median, IQR, 95th percentile,
mean CPU % and peak resident memory.
"""
import argparse
import json
import os
import pickle
import platform
import time

import numpy as np
import pandas as pd


def _timeit(fn, warmup, reps):
    for _ in range(warmup):
        fn()
    t = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter()
        fn()
        t[i] = time.perf_counter() - t0
    return t


def _proc():
    try:
        import psutil
        return psutil.Process()
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="scalp")
    ap.add_argument("--save-models")
    ap.add_argument("--load-models")
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--deep", action="store_true")
    args = ap.parse_args()

    from .config import get_config
    from .features import extract_features, zscore_segments
    from .preprocess import bandpass, resample
    cfg = get_config(args.set)
    b = cfg["benchmark"]
    import torch
    torch.set_num_threads(b["threads"])

    if args.load_models:
        bundle = pickle.load(open(os.path.join(args.load_models, "bundle.pkl"), "rb"))
    else:
        from sklearn.model_selection import StratifiedGroupKFold
        from .models_features import FEATURE_MODELS
        from .run import load_cache
        from .tasks import define_tasks
        X, F, meta = load_cache(cfg, args.cache)
        task = define_tasks(meta, args.cache)["stage1_pooled"]
        mt = meta[task["mask"]].reset_index(drop=True)
        Ft, Xt, y, g = F[task["mask"]], np.asarray(X)[task["mask"]], task["y"], mt["participant_id"].to_numpy()
        tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=cfg["seed"]).split(Ft, y, g))
        names = ["SVM-RBF (full)", "RF (full)", "SVM-cos (6 PCs)", "QSVM", "VQC", "MLP twin (6 PCs)"]
        models = {}
        for n in names:
            t0 = time.perf_counter()
            models[n] = FEATURE_MODELS[n][0](cfg, cfg["seed"]).fit(Ft[tr], y[tr], g[tr])
            models[n].log["bench_train_seconds"] = time.perf_counter() - t0
        if args.deep:
            from .models_deep import DeepModel
            for h in ["dense", "q_sel"]:
                t0 = time.perf_counter()
                models[h] = DeepModel(h, cfg, 0, device="cpu").fit(zscore_segments(Xt[tr]), y[tr], g[tr])
                models[h].log["bench_train_seconds"] = time.perf_counter() - t0
        raw = []
        man = pd.read_csv(cfg["paths"]["manifest"])
        from .data_io import canonical_channel, load_recording
        for _, row in man[man["source"] == "ds004504"].head(20).iterrows():
            x, names_, fs = load_recording(row)
            canon = [canonical_channel(c) for c in names_]
            idx = [canon.index(c.upper()) for c in cfg["preprocessing"]["common_channels"]]
            n = int(round(cfg["preprocessing"]["segment_samples"] / cfg["preprocessing"]["target_fs"] * fs))
            raw.append((x[idx, 60 * int(fs): 60 * int(fs) + n], fs))
        bundle = dict(models=models, segments=Xt[te][:200], raw=raw, cfg=cfg)
        if args.save_models:
            os.makedirs(args.save_models, exist_ok=True)
            pickle.dump(bundle, open(os.path.join(args.save_models, "bundle.pkl"), "wb"))

    models, segs, raw = bundle["models"], bundle["segments"], bundle["raw"]
    fs_t = cfg["preprocessing"]["target_fs"]
    proc = _proc()
    rows = []
    rng = np.random.default_rng(0)

    def record(model, stage, t, extra=None):
        rows.append(dict(model=model, stage=stage, n=len(t), median_ms=1e3 * np.median(t),
                         iqr_ms=1e3 * (np.percentile(t, 75) - np.percentile(t, 25)),
                         p95_ms=1e3 * np.percentile(t, 95), mean_ms=1e3 * t.mean(), **(extra or {})))

    if raw:
        x0, fs0 = raw[0]

        def pre():
            z = bandpass(x0, fs0, *cfg["preprocessing"]["bandpass"], cfg["preprocessing"]["filter_order"])
            z = resample(z, fs0, fs_t)
            return z - z.mean(0, keepdims=True)
        record("all", "preprocess", _timeit(pre, b["warmup"], b["repeats"]))
    one = lambda: segs[rng.integers(len(segs))][None]
    record("feature models", "features", _timeit(lambda: extract_features(np.asarray(one()), fs_t, cfg), b["warmup"], b["repeats"]))
    F1 = extract_features(np.asarray(segs), fs_t, cfg)[0]

    for name, m in models.items():
        if hasattr(getattr(m, "clf", None), "n_jobs"):
            m.clf.n_jobs = b["threads"]          # single-segment calls: no thread-pool start-up cost
        if hasattr(m, "pipe"):
            record(name, "transform", _timeit(lambda: m.pipe.transform(F1[[rng.integers(len(F1))]]), b["warmup"], b["repeats"]))
            if proc:
                proc.cpu_percent(None)
            t = _timeit(lambda: m.predict(F1[[rng.integers(len(F1))]]), b["warmup"], b["repeats"])
            extra = dict(cpu_percent=proc.cpu_percent(None) if proc else None,
                         rss_mb=proc.memory_info().rss / 2 ** 20 if proc else None,
                         n_support=m.log.get("n_support"), train_seconds=m.log.get("bench_train_seconds"))
            record(name, "model", t, extra)
        else:
            Z = zscore_segments(np.asarray(segs))
            if proc:
                proc.cpu_percent(None)
            t = _timeit(lambda: m.predict(Z[[rng.integers(len(Z))]]), b["warmup"], b["repeats"])
            record({"dense": "EEGNet", "q_sel": "QEEGNet"}.get(name, name), "model", t,
                   dict(cpu_percent=proc.cpu_percent(None) if proc else None,
                        rss_mb=proc.memory_info().rss / 2 ** 20 if proc else None,
                        train_seconds=m.log.get("bench_train_seconds"), n_params=m.log["params"]["total"]))

    # QSVM through PennyLane circuits (one compute-uncompute circuit per support vector)
    if "QSVM" in models:
        try:
            import pennylane as qml
            q = models["QSVM"]
            n = cfg["models"]["n_qubits"]
            dev = qml.device("default.qubit", wires=n)
            W = q.W
            sv = q.Ztr[q.clf.support_]

            @qml.qnode(dev)
            def kc(a, bb):
                qml.AngleEmbedding(a, wires=range(n), rotation="Y")
                qml.StronglyEntanglingLayers(W, wires=range(n))
                qml.adjoint(qml.StronglyEntanglingLayers)(W, wires=range(n))
                qml.adjoint(qml.AngleEmbedding)(bb, wires=range(n), rotation="Y")
                return qml.probs(wires=range(n))

            def pl_row():
                z = q.pipe.transform(F1[[rng.integers(len(F1))]])[0]
                return [kc(z, s)[0] for s in sv]
            record("QSVM (PennyLane circuits)", "model", _timeit(pl_row, 1, 5), dict(n_support=len(sv)))
        except Exception as e:
            print("PennyLane timing skipped:", e)

    out = args.out or os.path.join(cfg["paths"]["results"], f"benchmark_{platform.node()}.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    R = pd.DataFrame(rows)
    R.to_csv(out, index=False)
    from .run import environment
    json.dump(environment(), open(out.replace(".csv", "_environment.json"), "w"), indent=2)
    print(R.round(3).to_string())


if __name__ == "__main__":
    main()
