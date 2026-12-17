"""Turns results/<tag>/ into the tables and figures of the revised manuscript.
Every number in the paper should come from a file written here (results/<tag>/report/)."""
import glob
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .stats import holm, mcnemar_first_repeat, paired_compare, summarise

# pre-specified comparisons (A, B): each isolates one difference between paired models
COMPARISONS = [
    ("QSVM", "SVM-RBF (full)", "original kernel pair"),
    ("QSVM", "SVM-cos (6 PCs)", "quantum vs its exact classical twin (Eq. 2)"),
    ("SVM-cos (6 PCs)", "SVM-RBF (6 PCs)", "kernel form, same input"),
    ("SVM-RBF (6 PCs)", "SVM-RBF (full)", "input: 6 PCs vs all features"),
    ("QSVM (original circuit)", "SVM-RBF (6 PCs)", "original quantum circuit vs RBF, same input"),
    ("QSVM (original circuit)", "QSVM", "original circuit vs the circuit described in the first submission"),
    ("QSVM-ZZ", "QSVM-ZZ (no ZZ)", "data-dependent entanglement"),
    ("QSVM-ZZ", "SVM-RBF (6 PCs)", "ZZ quantum kernel vs RBF, same input"),
    ("VQC", "MLP twin (6 PCs)", "VQC vs parameter-matched classical twin"),
    ("RF (full)", "VQC", "original tabular pair"),
    ("RF (6 PCs)", "VQC", "tabular pair, same input"),
    ("QEEGNet", "EEGNet", "original deep pair"),
    ("QEEGNet", "EEGNet+bneck (MLP, matched)", "quantum head vs matched classical head"),
    ("QEEGNet", "QEEGNet (no entanglement)", "entanglement in the head"),
    ("EEGNet+bneck (MLP, matched)", "EEGNet", "bottleneck + head, classical"),
    ("SVM-RBF (full)", "Source oracle", "EEG model vs dataset identity alone"),
]
MAIN_ORDER = ["Source oracle", "SVM-RBF (full)", "SVM-RBF (6 PCs)", "SVM-cos (full)", "SVM-cos (6 PCs)", "QSVM", "QSVM (original circuit)",
              "QSVM-ZZ (no ZZ)", "QSVM-ZZ", "RF (full)", "RF (6 PCs)", "LogReg (6 PCs)", "MLP twin (6 PCs)", "VQC",
              "EEGNet", "EEGNet+bneck (linear)", "EEGNet+bneck (MLP, matched)", "EEGNet+bneck (trig)",
              "QEEGNet (no entanglement)", "QEEGNet"]


def _order(models):
    known = [m for m in MAIN_ORDER if m in models]
    return known + sorted(set(models) - set(known))


def _fmt(v, lo, hi):
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def latex_table(df, path, caption):
    cols = list(df.columns)
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", "\\small",
             "\\begin{tabular}{" + "l" * len(cols) + "}", "\\toprule",
             " & ".join(str(c).replace("_", " ") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v).replace("%", "\\%").replace("_", "\\_") for v in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(path, "w").write("\n".join(lines))


def make_report(cfg, tag):
    res = os.path.join(cfg["paths"]["results"], tag)
    rep = os.path.join(res, "report")
    os.makedirs(rep, exist_ok=True)
    nb, npm = cfg["stats"]["n_boot"], cfg["stats"]["n_perm"]
    all_summ, all_cmp = [], []
    for f in sorted(glob.glob(os.path.join(res, "predictions", "*.csv.gz"))):
        task = os.path.basename(f).replace(".csv.gz", "")
        meta = json.load(open(f.replace(".csv.gz", ".json")))
        P = pd.read_csv(f)
        K = len(meta["classes"])
        print(f"report: {task}")
        by = {m: d for m, d in P.groupby("model")}
        for m in _order(list(by)):
            for level in ["segment", "participant"]:
                s = summarise(by[m], K, nb, level=level)
                all_summ.append(dict(task=task, model=m, classes="/".join(meta["classes"]), **s))
        rows = []
        for a, b, why in COMPARISONS:
            if a in by and b in by:
                for level in ["segment", "participant"]:
                    c = paired_compare(by[a], by[b], K, n_boot=nb, n_perm=npm, level=level)
                    if level == "segment":
                        c.update({f"mcnemar_{k}": v for k, v in mcnemar_first_repeat(by[a], by[b]).items()})
                    rows.append(dict(task=task, model_a=a, model_b=b, question=why, **c))
        if rows:
            r = pd.DataFrame(rows)
            for level in ["segment", "participant"]:
                m = r["level"] == level
                r.loc[m, "p_holm"] = holm(r.loc[m, "p_perm"])
            all_cmp.append(r)
    S = pd.DataFrame(all_summ)
    S.to_csv(os.path.join(rep, "summary_all_tasks.csv"), index=False)
    if all_cmp:
        C = pd.concat(all_cmp)
        C.to_csv(os.path.join(rep, "paired_comparisons.csv"), index=False)
    # compact manuscript tables
    for task, d in S[S["level"] == "segment"].groupby("task"):
        dp = S[(S["level"] == "participant") & (S["task"] == task)].set_index("model")
        t = pd.DataFrame({
            "Model": d["model"],
            "Participants": d["n_participants"],
            "BAcc % [95% CI]": [_fmt(r.balanced_accuracy, r.balanced_accuracy_ci_lo, r.balanced_accuracy_ci_hi) for r in d.itertuples()],
            "Macro-F1": d["macro_f1"].round(3),
            "kappa": d["kappa"].round(3),
            "MCC": d["mcc"].round(3),
            "SD over repeats (pp)": (100 * d["balanced_accuracy_sd_reps"]).round(1),
            "Participant-level BAcc %": [_fmt(dp.loc[m, "balanced_accuracy"], dp.loc[m, "balanced_accuracy_ci_lo"],
                                              dp.loc[m, "balanced_accuracy_ci_hi"]) if m in dp.index else "" for m in d["model"]],
        })
        t.to_csv(os.path.join(rep, f"table_{task}.csv"), index=False)
        latex_table(t, os.path.join(rep, f"table_{task}.tex"), task.replace("_", " "))
        _dotplot(d, task, os.path.join(rep, f"fig_bacc_{task}.pdf"))
    _hierarchy_cm(S, rep)
    _hyperparameters(res, rep)
    _optional(res, rep)
    _training_curves(res, rep)
    print(f"report written to {rep}")


def _training_curves(res, rep, task="stage1_pooled"):
    """Median validation-loss curves per model (neural networks and VQC) and VQC gradient norms."""
    curves = []
    for f in glob.glob(os.path.join(res, "logs", task, "*.json")):
        L = json.load(open(f))
        if "history" in L:
            for h in L["history"]:
                curves.append(dict(model=os.path.basename(f).split("__")[0], **h))
    if not curves:
        return
    C = pd.DataFrame(curves)
    C.to_csv(os.path.join(rep, f"training_curves_{task}.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for m, d in C.groupby("model"):
        g = d.groupby("epoch")[["train_loss", "val_loss"]].median()
        axes[0].plot(g.index, g["val_loss"], label=m, lw=1)
        if "grad_norm_median" in d:
            gn = d.groupby("epoch")["grad_norm_median"].median()
            if gn.notna().any():
                axes[1].semilogy(gn.index, gn, label=m, lw=1)
    axes[0].set(xlabel="epoch", ylabel="validation loss (median over folds)")
    axes[1].set(xlabel="epoch", ylabel="gradient norm (median)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(rep, f"fig_training_curves_{task}.pdf"))
    plt.close(fig)


def _dotplot(d, task, path):
    d = d.set_index("model").loc[_order(list(d["model"]))]
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(d) + 1.2))
    y = np.arange(len(d))[::-1]
    q = d.index.str.contains("QSVM|VQC|QEEGNet")
    col = np.where(q, "#008a17", "#257de0")
    col[d.index == "Source oracle"] = "#555555"
    ax.errorbar(d["balanced_accuracy"], y, xerr=[d["balanced_accuracy"] - d["balanced_accuracy_ci_lo"],
                                                   d["balanced_accuracy_ci_hi"] - d["balanced_accuracy"]],
                fmt="none", ecolor=col, elinewidth=1.4)
    ax.scatter(d["balanced_accuracy"], y, c=col, zorder=3, s=22)
    ax.axvline(0.5 if "classes" not in d or d["classes"].iloc[0].count("/") == 1 else 1 / (d["classes"].iloc[0].count("/") + 1),
               ls=":", c="k", lw=0.8)
    ax.set_yticks(y, d.index, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Balanced accuracy (participant-cluster bootstrap 95% CI)", fontsize=8)
    ax.set_title(task.replace("_", " "), fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _hierarchy_cm(S, rep):
    d = S[(S["task"] == "hierarchy_end_to_end") & (S["level"] == "segment")]
    if d.empty:
        return
    models = [m for m in _order(list(d["model"])) if "flat" not in m][:9]
    n = len(models)
    fig, axes = plt.subplots(int(np.ceil(n / 3)), 3, figsize=(9, 3 * int(np.ceil(n / 3))))
    labels = d["classes"].iloc[0].split("/")
    for ax, m in zip(np.ravel(axes), models):
        cm = np.array(d[d["model"] == m]["confusion"].iloc[0])
        rn = cm / cm.sum(1, keepdims=True)
        ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax.text(j, i, f"{cm[i, j]:.0f}\n{100 * rn[i, j]:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if rn[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(labels)), [l[:8] for l in labels], fontsize=7)
        ax.set_yticks(range(len(labels)), [l[:8] for l in labels], fontsize=7)
        ax.set_title(m, fontsize=8)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "fig_hierarchy_confusion.pdf"))
    plt.close(fig)


def _hyperparameters(res, rep):
    rows = []
    for f in glob.glob(os.path.join(res, "logs", "*", "*.json")):
        task = os.path.basename(os.path.dirname(f))
        name = os.path.basename(f).split("__")[0]
        L = json.load(open(f))
        for stage, l in ([("", L)] if "stage1" not in L else [("stage1", L["stage1"]), ("stage2", L["stage2"])]):
            rows.append(dict(task=task, model=name, stage=stage, C=l.get("C"), gamma=l.get("gamma"),
                             n_support=l.get("n_support"), n_params=l.get("n_params") or (l.get("params") or {}).get("total"),
                             epochs=l.get("epochs"), train_bacc=l.get("train_balanced_accuracy"),
                             train_seconds=l.get("train_seconds"), pca_cumulative=l.get("pca_cumulative"),
                             predict_ms=1000 * l["predict_seconds_per_segment"] if l.get("predict_seconds_per_segment") else None))
    if rows:
        H = pd.DataFrame(rows)
        H.to_csv(os.path.join(rep, "hyperparameters_selected_per_fold.csv"), index=False)
        agg = H.groupby(["task", "model"]).agg(
            C_mode=("C", lambda s: s.mode().iloc[0] if s.notna().any() else None),
            gamma_mode=("gamma", lambda s: s.mode().iloc[0] if s.notna().any() else None),
            n_params=("n_params", "max"), epochs_median=("epochs", "median"),
            train_bacc_mean=("train_bacc", "mean"), train_seconds_median=("train_seconds", "median"),
            pca_cumulative_mean=("pca_cumulative", "mean"), predict_ms_median=("predict_ms", "median"))
        agg.to_csv(os.path.join(rep, "hyperparameters_summary.csv"))


def _optional(res, rep):
    f = glob.glob(os.path.join(res, "vqc_sensitivity_*.csv"))
    if f:
        V = pd.read_csv(f[0])
        g = V.groupby(["readout", "layers", "init", "entangle"], dropna=False).agg(
            test_bacc_mean=("test_bacc", "mean"), test_bacc_sd=("test_bacc", "std"),
            train_bacc_mean=("train_bacc", "mean"), n_params=("n_params", "first"), epochs=("epochs", "median"))
        g.to_csv(os.path.join(rep, "vqc_sensitivity_summary.csv"))
    f = glob.glob(os.path.join(res, "qsvm_noise_*.csv"))
    if f:
        N = pd.read_csv(f[0])
        N.groupby(["shots", "p_depol"]).test_bacc.agg(["mean", "std"]).to_csv(os.path.join(rep, "qsvm_noise_summary.csv"))
    for f in glob.glob(os.path.join(res, "kernel_equivalence_*.csv")):
        E = pd.read_csv(f)
        E.describe(include="all").to_csv(os.path.join(rep, "summary_" + os.path.basename(f)))
    sm = os.path.join(res, "split_manifest.csv")
    if os.path.exists(sm):
        M = pd.read_csv(sm)
        p = M.groupby(["task", "repeat", "fold", "partition", "source", "group"]).agg(
            participants=("participant_id", "nunique"), segments=("n_segments", "sum")).reset_index()
        p.groupby(["task", "partition", "source", "group"])[["participants", "segments"]].agg(["mean", "min", "max"]) \
            .to_csv(os.path.join(rep, "partition_counts.csv"))
