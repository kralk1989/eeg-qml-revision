"""Command-line entry point.

  python -m src.run manifest
  python -m src.run preprocess  --cache scalp            (and --cache bonn)
  python -m src.run experiments --cache scalp --tag main [--tasks stage1_pooled,...] [--models ...] [--deep]
  python -m src.run vqc-sensitivity --cache scalp --tag main
  python -m src.run noise --cache scalp --tag main
  python -m src.run report --tag main
Any setting in src/config.py can be overridden with --set key=value.
"""
import argparse
import gzip
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from .config import get_config
from .data_io import build_manifest
from .features import extract_features, zscore_segments
from .models_features import CORE_FEATURE_MODELS, FEATURE_MODELS, KernelSVM, TorchTabular
from .tasks import SCALP_SOURCES, define_tasks


# ----------------------------------------------------------------------------- helpers
def environment():
    import importlib
    env = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
               processor=platform.processor(), cpu_count=os.cpu_count())
    for m in ["numpy", "scipy", "sklearn", "pandas", "torch", "mne", "pennylane", "mne_icalabel", "psutil"]:
        try:
            env[m] = importlib.import_module(m).__version__
        except Exception:
            env[m] = None
    try:
        import torch
        env["torch_threads"] = torch.get_num_threads()
        env["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return env


def load_cache(cfg, name, channels=None):
    d = os.path.join(cfg["paths"]["cache"], name)
    X = np.load(os.path.join(d, "segments.npy"), mmap_mode="r")
    meta = pd.read_csv(os.path.join(d, "segments.csv"))
    if channels:
        allch = cfg["preprocessing"]["common_channels"]
        X = X[:, [allch.index(c) for c in channels]]
    fpath = os.path.join(d, f"features_{cfg['features']['power_mode']}_{'-'.join(channels) if channels else 'all'}.npy")
    if os.path.exists(fpath):
        F = np.load(fpath)
    else:
        F, _ = extract_features(np.asarray(X), cfg["preprocessing"]["target_fs"], cfg)
        np.save(fpath, F)
    return X, F, meta


def make_splits(task, meta_t, cfg, repeat):
    y, g = task["y"], meta_t["participant_id"].to_numpy()
    if task["split"] == "loso":
        src = meta_t["source"].to_numpy()
        return [(np.where(src != s)[0], np.where(src == s)[0], s) for s in SCALP_SOURCES if (src == s).any()]
    k = min(cfg["cv"]["n_splits"], len(np.unique(g)))
    sgkf = StratifiedGroupKFold(k, shuffle=True, random_state=cfg["seed"] + repeat)
    return [(tr, te, f) for f, (tr, te) in enumerate(sgkf.split(np.zeros(len(y)), y, g))]


def check_and_log_split(tr, te, meta_t, rows, task_name, repeat, fold):
    ptr, pte = set(meta_t["participant_id"].iloc[tr]), set(meta_t["participant_id"].iloc[te])
    overlap = ptr & pte
    if overlap:
        raise AssertionError(f"{task_name} r{repeat} f{fold}: participants in train AND test: {sorted(overlap)[:5]}")
    for part, idx in (("train", tr), ("test", te)):
        c = meta_t.iloc[idx].groupby(["participant_id", "source", "group"]).size()
        for (pid, src, grp), n in c.items():
            rows.append(dict(task=task_name, repeat=repeat, fold=fold, partition=part, participant_id=pid,
                             source=src, group=grp, n_segments=int(n)))


def undersample_participants(tr, y, groups, seed, subtype):
    """Ablation: drop randomly chosen TRAINING participants of the larger classes until every class
    has as many participants as the smallest one, keeping each class's subtype mix (e.g. AD/FTD/PD)
    proportional. Class weights are used instead in the main analysis."""
    rng = np.random.default_rng(seed)
    pc = pd.DataFrame(dict(p=groups[tr], y=y[tr], s=subtype[tr])).drop_duplicates("p")
    n = pc["y"].value_counts().min()
    keep = set()
    for c, d in pc.groupby("y"):
        share = d["s"].value_counts() / len(d) * n
        alloc = np.floor(share).astype(int)
        for k in (share - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
            alloc[k] += 1
        for sub, k in alloc.items():
            keep |= set(rng.choice(d.loc[d["s"] == sub, "p"].to_numpy(), k, replace=False))
    return tr[np.isin(groups[tr], list(keep))]


class SourceOracle:
    """Predicts the majority training class of the segment's source and ignores the EEG."""

    def __init__(self, src):
        self.src = src

    def fit(self, idx, y):
        s, yt = self.src[idx], y[idx]
        self.overall = np.bincount(yt).argmax()
        self.map = {v: np.bincount(yt[s == v]).argmax() for v in np.unique(s)}
        self.K = y.max() + 1
        self.log = {"mapping": {k: int(v) for k, v in self.map.items()}}
        return self

    def predict(self, idx):
        p = np.array([self.map.get(v, self.overall) for v in self.src[idx]])
        return p, np.eye(self.K)[p]


def _pred_rows(task_name, model, repeat, fold, seed, meta_te, y_true, y_pred, scores):
    df = pd.DataFrame(dict(task=task_name, model=model, repeat=repeat, fold=str(fold), seed=seed,
                           segment_id=meta_te["segment_id"].to_numpy(), participant_id=meta_te["participant_id"].to_numpy(),
                           source=meta_te["source"].to_numpy(), y_true=y_true, y_pred=y_pred))
    for k in range(scores.shape[1]):
        df[f"score_{k}"] = scores[:, k]
    return df


def _softmax(s):
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ----------------------------------------------------------------------------- core loop
def fit_predict(name, cfg, seed, Ftr, ytr, gtr, Fte, Xtr=None, Xte=None, deep=False):
    if deep:
        from .models_deep import DeepModel
        m = DeepModel(name, cfg, seed).fit(Xtr, ytr, gtr)
        pte, ste = m.predict(Xte)
        ptr, _ = m.predict(Xtr)
    else:
        m = FEATURE_MODELS[name][0](cfg, seed).fit(Ftr, ytr, gtr)
        t0 = time.perf_counter()
        pte, ste = m.predict(Fte)
        m.log["predict_seconds_per_segment"] = (time.perf_counter() - t0) / len(Fte)
        ptr, _ = m.predict(Ftr)
    m.log["train_balanced_accuracy"] = balanced_accuracy_score(ytr, ptr)
    return m, pte, ste


def run_task(task_name, task, X, F, meta, cfg, out, models, deep_heads, split_rows):
    mask = task["mask"]
    meta_t = meta[mask].reset_index(drop=True)
    idx_all = np.where(mask)[0]
    Ft = F[mask]
    y = task["y"]
    groups = meta_t["participant_id"].to_numpy()
    src = meta_t["source"].to_numpy()
    preds, equiv = [], []
    logdir = os.path.join(out, "logs", task_name)
    os.makedirs(logdir, exist_ok=True)
    hier = task_name == "hierarchy_end_to_end"
    n_rep = 1 if task["split"] == "loso" else cfg["cv"]["n_repeats"]
    n_rep_deep = 1 if task["split"] == "loso" else cfg["cv"]["deep_repeats"]
    for r in range(n_rep):
        for tr, te, fold in make_splits(task, meta_t, cfg, r):
            seed = cfg["seed"] + 1000 * r + (fold if isinstance(fold, int) else 0)
            if cfg["cv"].get("undersample_participants"):
                tr = undersample_participants(tr, y, groups, seed, meta_t["group"].to_numpy())
            check_and_log_split(tr, te, meta_t, split_rows, task_name, r, fold)
            mt = meta_t.iloc[te]
            if not task_name.startswith("source_id"):          # dataset-identity oracle (trivial for source_id)
                o = SourceOracle(src).fit(tr, y)
                p, s = o.predict(te)
                preds.append(_pred_rows(task_name, "Source oracle", r, fold, 0, mt, y[te], p, s))
            fitted = {}
            for name in models:
                if task["split"] == "loso" and name not in CORE_FEATURE_MODELS:
                    continue
                t0 = time.perf_counter()
                if hier:
                    p, s, log = cascade(name, cfg, seed, Ft, y, groups, tr, te, deep=False)
                    flat_m, fp, fs_ = fit_predict(name, cfg, seed, Ft[tr], y[tr], groups[tr], Ft[te])
                    preds.append(_pred_rows(task_name, name + " [flat 3-class]", r, fold, 0, mt, y[te], fp, fs_))
                else:
                    m, p, s = fit_predict(name, cfg, seed, Ft[tr], y[tr], groups[tr], Ft[te])
                    log, fitted[name] = m.log, m
                preds.append(_pred_rows(task_name, name, r, fold, 0, mt, y[te], p, s))
                log["wall_seconds"] = time.perf_counter() - t0
                _dump_json(log, os.path.join(logdir, f"{_slug(name)}__r{r}_f{fold}.json"))
                print(f"  {task_name} r{r} f{fold} {name:22s} bAcc={balanced_accuracy_score(y[te], p):.3f} "
                      f"({log['wall_seconds']:.1f}s)", flush=True)
            if "QSVM" in fitted and "SVM-cos (6 PCs)" in fitted:
                equiv.append(dict(repeat=r, fold=fold, **kernel_equivalence(fitted["QSVM"], fitted["SVM-cos (6 PCs)"], Ft[te])))
            if deep_heads and r < n_rep_deep:
                Xz_tr = zscore_segments(np.asarray(X[idx_all[tr]]))
                Xz_te = zscore_segments(np.asarray(X[idx_all[te]]))
                for head in deep_heads:
                    for ds in cfg["cv"]["deep_seeds"]:
                        t0 = time.perf_counter()
                        if hier:
                            p, s, log = cascade(head, cfg, ds, None, y, groups, tr, te, deep=True, Xz=(Xz_tr, Xz_te))
                        else:
                            m, p, s = fit_predict(head, cfg, ds, None, y[tr], groups[tr], None, Xz_tr, Xz_te, deep=True)
                            log = m.log
                            import torch
                            ck = os.path.join(out, "checkpoints", task_name)
                            os.makedirs(ck, exist_ok=True)
                            torch.save(m.net.state_dict(), os.path.join(ck, f"{head}__r{r}_f{fold}_s{ds}.pt"))
                        from .models_deep import HEAD_LABEL
                        preds.append(_pred_rows(task_name, HEAD_LABEL[head], r, fold, ds, mt, y[te], p, s))
                        log["wall_seconds"] = time.perf_counter() - t0
                        _dump_json(log, os.path.join(logdir, f"{head}__r{r}_f{fold}_s{ds}.json"))
                        print(f"  {task_name} r{r} f{fold} {HEAD_LABEL[head]:28s} s{ds} "
                              f"bAcc={balanced_accuracy_score(y[te], p):.3f} ({log['wall_seconds']:.0f}s)", flush=True)
    P = pd.concat(preds, ignore_index=True)
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
    P.to_csv(os.path.join(out, "predictions", f"{task_name}.csv.gz"), index=False, compression="gzip")
    if equiv:
        pd.DataFrame(equiv).to_csv(os.path.join(out, f"kernel_equivalence_{task_name}.csv"), index=False)
    _dump_json(dict(classes=task["classes"], description=task["description"], split=task["split"]),
               os.path.join(out, "predictions", f"{task_name}.json"), indent=2)


def _dump_json(obj, path, **kw):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, default=_json_default, **kw)


def _slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def kernel_equivalence(q, c, Fte):
    """Pipeline-level check of Eq. (2): same input, same C grid, same solver."""
    Kq_tr, Kc_tr = q.Ktr, c.Ktr
    Kq_te, Kc_te = q.test_kernel(Fte), c.test_kernel(Fte)
    dq, dc = q.clf.decision_function(Kq_te), c.clf.decision_function(Kc_te)
    return dict(max_abs_diff_train_gram=float(np.abs(Kq_tr - Kc_tr).max()),
                max_abs_diff_test_gram=float(np.abs(Kq_te - Kc_te).max()),
                max_abs_diff_decision=float(np.abs(dq - dc).max()),
                prediction_agreement=float(np.mean(q.clf.predict(Kq_te) == c.clf.predict(Kc_te))),
                same_C=bool(q.C == c.C), C_qsvm=q.C, C_cos=c.C,
                same_support_vectors=bool(np.array_equal(q.clf.support_, c.clf.support_)),
                train_seconds_qsvm=q.log["train_seconds"], train_seconds_cos=c.log["train_seconds"])


def cascade(name, cfg, seed, F, y, groups, tr, te, deep, Xz=None):
    """Stage 1 (normal vs disorder) then stage 2 (neurodev vs neurodeg) on predicted disorders.
    Classes in y: 0 normal, 1 neurodevelopmental, 2 neurodegenerative."""
    y1 = (y > 0).astype(int)
    dis_tr = tr[y[tr] > 0]
    y2 = y - 1
    if deep:
        Xtr, Xte = Xz
        pos = {i: k for k, i in enumerate(tr)}
        dsub = np.array([pos[i] for i in dis_tr])
        m1, p1, s1 = fit_predict(name, cfg, seed, None, y1[tr], groups[tr], None, Xtr, Xte, deep=True)
        m2, _, s2 = fit_predict(name, cfg, seed, None, y2[dis_tr], groups[dis_tr], None, Xtr[dsub], Xte, deep=True)
    else:
        m1, p1, s1 = fit_predict(name, cfg, seed, F[tr], y1[tr], groups[tr], F[te])
        m2, _, s2 = fit_predict(name, cfg, seed, F[dis_tr], y2[dis_tr], groups[dis_tr], F[te])
    pr1, pr2 = _softmax(s1), _softmax(s2)
    pred = np.where(p1 == 0, 0, 1 + pr2.argmax(1))
    scores = np.log(np.stack([pr1[:, 0], pr1[:, 1] * pr2[:, 0], pr1[:, 1] * pr2[:, 1]], 1) + 1e-12)
    log = dict(stage1=m1.log, stage2=m2.log)
    return pred, scores, log


# ----------------------------------------------------------------------------- sub-commands
def cmd_experiments(cfg, args):
    out = os.path.join(cfg["paths"]["results"], args.tag)
    os.makedirs(out, exist_ok=True)
    _dump_json(cfg, os.path.join(out, "config_used.json"), indent=2)
    _dump_json(environment(), os.path.join(out, "environment.json"), indent=2)
    channels = args.channels.split(",") if args.channels else None
    X, F, meta = load_cache(cfg, args.cache, channels)
    tasks = define_tasks(meta, args.cache)
    sel = args.tasks.split(",") if args.tasks else list(tasks)
    models = [m for m in args.models.split(",") if m] if args.models is not None else list(FEATURE_MODELS)
    deep_tasks = set(args.deep_tasks.split(",")) if args.deep_tasks else {"stage1_pooled", "stage2_disorder_group", "hierarchy_end_to_end"}
    split_rows = []
    for t in sel:
        print(f"== {t}: {tasks[t]['description']}")
        heads = cfg["models"]["eegnet_heads"] if (args.deep and t in deep_tasks) else []
        if t == "hierarchy_end_to_end" and heads:
            heads = [h for h in heads if h in ("dense", "q_sel")]      # cascade = 2 networks per head
        run_task(t, tasks[t], X, F, meta, cfg, out, models, heads, split_rows)
        pd.DataFrame(split_rows).to_csv(os.path.join(out, "split_manifest.csv"), index=False)


def cmd_vqc_sensitivity(cfg, args):
    """Depth x initialisation x entanglement x seed for the VQC on stage 1, first repeat only."""
    out = os.path.join(cfg["paths"]["results"], args.tag)
    os.makedirs(out, exist_ok=True)
    X, F, meta = load_cache(cfg, args.cache)
    task = define_tasks(meta, args.cache)[args.task]
    meta_t = meta[task["mask"]].reset_index(drop=True)
    Ft, y, g = F[task["mask"]], task["y"], meta_t["participant_id"].to_numpy()
    sv = cfg["models"]["vqc_sensitivity"]
    rows, hist = [], []
    readouts = ["softmax_z"] + (["z0_mse"] if len(task["classes"]) == 2 else [])
    for tr, te, fold in make_splits(task, meta_t, cfg, 0):
        for L in sv["n_layers"]:
            for init in sv["init"]:
                for ent in sv["entangle"]:
                    for ro in readouts:
                        for s in sv["seeds"]:
                            m = TorchTabular("vqc", cfg, s, n_layers=L, init=init, entangle=ent, readout=ro).fit(Ft[tr], y[tr], g[tr])
                            p, _ = m.predict(Ft[te])
                            rows.append(dict(fold=fold, layers=L, init=init, entangle=ent, readout=ro, seed=s,
                                             n_params=m.log["n_params"], epochs=m.log["epochs"],
                                             test_bacc=balanced_accuracy_score(y[te], p),
                                             train_bacc=balanced_accuracy_score(y[tr], m.predict(Ft[tr])[0])))
                            for h in m.log["history"]:
                                hist.append(dict(fold=fold, layers=L, init=init, entangle=ent, readout=ro, seed=s, **h))
                            print(f"  VQC L={L} init={init} ent={ent} {ro} s{s} f{fold}: {rows[-1]['test_bacc']:.3f}", flush=True)
        for s in sv["seeds"]:
            m = TorchTabular("mlp", cfg, s).fit(Ft[tr], y[tr], g[tr])
            rows.append(dict(fold=fold, layers=None, init="default", entangle=None, readout="MLP twin", seed=s,
                             n_params=m.log["n_params"], epochs=m.log["epochs"],
                             test_bacc=balanced_accuracy_score(y[te], m.predict(Ft[te])[0]),
                             train_bacc=balanced_accuracy_score(y[tr], m.predict(Ft[tr])[0])))
    pd.DataFrame(rows).to_csv(os.path.join(out, f"vqc_sensitivity_{args.task}.csv"), index=False)
    pd.DataFrame(hist).to_csv(os.path.join(out, f"vqc_training_curves_{args.task}.csv.gz"), index=False, compression="gzip")


def cmd_noise(cfg, args):
    """Finite shots and global depolarising noise on the QSVM kernel (stage 1, first repeat)."""
    out = os.path.join(cfg["paths"]["results"], args.tag)
    os.makedirs(out, exist_ok=True)
    X, F, meta = load_cache(cfg, args.cache)
    task = define_tasks(meta, args.cache)[args.task]
    meta_t = meta[task["mask"]].reset_index(drop=True)
    Ft, y, g = F[task["mask"]], task["y"], meta_t["participant_id"].to_numpy()
    rows = []
    for tr, te, fold in make_splits(task, meta_t, cfg, 0):
        for shots in [None] + cfg["noise"]["shots"]:
            for p in cfg["noise"]["depolarizing"]:
                noise = None if (shots is None and p == 0) else dict(shots=shots, p_depol=p, n_qubits=cfg["models"]["n_qubits"])
                m = KernelSVM("qsvm", "pca6", cfg, cfg["seed"], noise=noise).fit(Ft[tr], y[tr], g[tr])
                pr, _ = m.predict(Ft[te])
                rows.append(dict(fold=fold, shots=shots or "exact", p_depol=p, C=m.C,
                                 test_bacc=balanced_accuracy_score(y[te], pr)))
                print(f"  noise shots={shots} p={p} f{fold}: {rows[-1]['test_bacc']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, f"qsvm_noise_{args.task}.csv"), index=False)


def cmd_feature_audit(cfg, args):
    """Feature-level audit: definitions, per-feature variance and distributions by source and group,
    and descriptive PCA explained variance (the models refit PCA inside every training fold)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from .features import extract_features
    out = os.path.join(cfg["paths"]["results"], args.tag, "feature_audit")
    os.makedirs(out, exist_ok=True)
    X, F, meta = load_cache(cfg, args.cache)
    _, names = extract_features(np.asarray(X[:2]), cfg["preprocessing"]["target_fs"], cfg)
    ch = cfg["preprocessing"]["common_channels"] if not args.cache.startswith("bonn") else ["EEG"]
    if X.shape[1] == 1 and len(ch) > 1:
        ch = ["-".join(ch)]
    names = [f"{ch[int(n.split('_')[0])]}_{n.split('_', 1)[1]}" for n in names]
    D = pd.DataFrame(F, columns=names)
    st = D.describe().T
    st["variance"] = D.var()
    st["near_zero_variance"] = st["variance"] < 1e-8
    st.to_csv(os.path.join(out, "feature_statistics.csv"))
    D2 = pd.concat([meta[["source", "group"]], D], axis=1)
    D2.groupby(["source", "group"]).agg(["mean", "std"]).T.to_csv(os.path.join(out, "feature_by_source_group.csv"))
    Z = StandardScaler().fit_transform(F)
    pca = PCA().fit(Z)
    pd.DataFrame(dict(component=np.arange(1, len(pca.explained_variance_ratio_) + 1),
                      explained=pca.explained_variance_ratio_,
                      cumulative=np.cumsum(pca.explained_variance_ratio_))).to_csv(os.path.join(out, "pca_explained_variance.csv"), index=False)
    base = cfg["features"]["names"] if cfg["features"]["power_mode"] == "relative" else None
    base = base or [n.split("_", 1)[1] for n in names[:10]]
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    lab = meta["source"].str.replace("_", " ") + "\n" + meta["group"]
    order = sorted(lab.unique())
    for ax, b in zip(axes.ravel(), base):
        v = D[[c for c in names if c.endswith("_" + b)]].mean(1)
        ax.boxplot([v[lab == o] for o in order], showfliers=False)
        ax.set_xticks(range(1, len(order) + 1), order, rotation=90, fontsize=6)
        ax.set_title(b + " (mean over channels)", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "feature_distributions.pdf"))
    plt.close(fig)
    print(f"feature audit written to {out}; near-zero-variance features: {int(st['near_zero_variance'].sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["manifest", "preprocess", "experiments", "vqc-sensitivity", "noise", "report", "feature-audit"])
    ap.add_argument("--cache", default="scalp")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--tasks")
    ap.add_argument("--task", default="stage1_pooled")
    ap.add_argument("--models")
    ap.add_argument("--channels", help="e.g. Cz for the single-channel ablation")
    ap.add_argument("--deep", action="store_true", help="also train the six EEGNet variants")
    ap.add_argument("--deep-tasks")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    cfg = get_config(args.set)
    np.random.seed(cfg["seed"])
    if args.command == "manifest":
        build_manifest(cfg)
    elif args.command == "preprocess":
        from .preprocess import preprocess
        m = pd.read_csv(cfg["paths"]["manifest"])
        sources = ["bonn"] if args.cache.startswith("bonn") else SCALP_SOURCES
        preprocess(cfg, m, args.cache, sources)
    elif args.command == "experiments":
        cmd_experiments(cfg, args)
    elif args.command == "vqc-sensitivity":
        cmd_vqc_sensitivity(cfg, args)
    elif args.command == "noise":
        cmd_noise(cfg, args)
    elif args.command == "feature-audit":
        cmd_feature_audit(cfg, args)
    elif args.command == "report":
        from .report import make_report
        make_report(cfg, args.tag)


if __name__ == "__main__":
    main()
