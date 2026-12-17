"""Metrics and participant-clustered inference.

Segments from the same participant are not independent, so every interval and test here
resamples or permutes PARTICIPANTS, never segments:
  * cluster bootstrap: participants resampled with replacement within each true class;
    the metric is recomputed from the summed confusion matrices (averaged over CV repeats/seeds).
  * paired cluster permutation test: under H0 the two models are exchangeable within a
    participant, so each participant's pair of confusion matrices is swapped at random.
  * Holm correction across the pre-specified comparisons of a task.
A segment-level exact McNemar test (first repeat) is also reported, labelled as ignoring clustering.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm


def metrics_from_cm(cm):
    cm = np.asarray(cm, float)
    n = cm.sum()
    tp = np.diag(cm)
    t = cm.sum(1)
    p = cm.sum(0)
    rec = np.divide(tp, t, out=np.zeros_like(tp), where=t > 0)
    prec = np.divide(tp, p, out=np.zeros_like(tp), where=p > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    acc = tp.sum() / n
    pe = (t * p).sum() / n ** 2
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    c, s = tp.sum(), n
    den = np.sqrt((s ** 2 - (p ** 2).sum()) * (s ** 2 - (t ** 2).sum()))
    mcc = (c * s - (p * t).sum()) / den if den > 0 else 0.0
    out = dict(accuracy=acc, balanced_accuracy=rec.mean(), macro_f1=f1.mean(), kappa=kappa, mcc=mcc, n=n)
    for k in range(len(tp)):
        out[f"recall_{k}"], out[f"precision_{k}"], out[f"f1_{k}"] = rec[k], prec[k], f1[k]
    return out


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def _softmax(s):
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def replicate_col(df):
    return df["repeat"].astype(str) + "_" + df["seed"].astype(str)


def participant_cms(df, K, level="segment"):
    """Return participant ids, their true class, and confusion matrices [P, K, K]
    averaged over replicates (repeat x seed). level='participant' aggregates each
    participant's segments by mean softmax score before deciding."""
    df = df.assign(rep=replicate_col(df))
    reps = df["rep"].unique()
    pids = np.array(sorted(df["participant_id"].unique()))
    pidx = {p: i for i, p in enumerate(pids)}
    cms = np.zeros((len(pids), K, K))
    ytrue = np.zeros(len(pids), int)
    score_cols = [c for c in df.columns if c.startswith("score_")]
    for rep, d in df.groupby("rep"):
        if level == "segment":
            for (pid, yt, yp), n in d.groupby(["participant_id", "y_true", "y_pred"]).size().items():
                cms[pidx[pid], yt, yp] += n
                ytrue[pidx[pid]] = yt
        else:
            prob = _softmax(d[score_cols].to_numpy(float))
            agg = pd.DataFrame(prob).groupby(d["participant_id"].to_numpy()).mean()
            yt = d.groupby("participant_id")["y_true"].first()
            for pid, row in agg.iterrows():
                cms[pidx[pid], yt[pid], int(np.argmax(row.to_numpy()))] += 1
                ytrue[pidx[pid]] = yt[pid]
    return pids, ytrue, cms / len(reps)


def _strat_boot_idx(ytrue, rng):
    idx = []
    for c in np.unique(ytrue):
        m = np.where(ytrue == c)[0]
        idx.append(rng.choice(m, len(m), replace=True))
    return np.concatenate(idx)


def summarise(df, K, n_boot=2000, seed=0, level="segment"):
    """Point estimates averaged over replicates, replicate SD, and participant-cluster bootstrap CIs."""
    rep_metrics = []
    for rep, d in df.assign(rep=replicate_col(df)).groupby("rep"):
        _, _, cm = participant_cms(d, K, level)
        rep_metrics.append(metrics_from_cm(cm.sum(0)))
    rm = pd.DataFrame(rep_metrics)
    pids, yt, cms = participant_cms(df, K, level)
    point = metrics_from_cm(cms.sum(0))
    rng = np.random.default_rng(seed)
    boots = pd.DataFrame([metrics_from_cm(cms[_strat_boot_idx(yt, rng)].sum(0)) for _ in range(n_boot)])
    out = {"level": level, "n_participants": len(pids), "n_replicates": len(rm)}
    for k in ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "mcc"]:
        out[k] = point[k]
        out[k + "_sd_reps"] = rm[k].std(ddof=1) if len(rm) > 1 else np.nan
        out[k + "_ci_lo"], out[k + "_ci_hi"] = np.percentile(boots[k], [2.5, 97.5])
    for c in range(K):
        out[f"recall_{c}"], out[f"precision_{c}"], out[f"f1_{c}"] = point[f"recall_{c}"], point[f"precision_{c}"], point[f"f1_{c}"]
    out["confusion"] = cms.sum(0).round(2).tolist()
    return out


def paired_compare(dfA, dfB, K, metric="balanced_accuracy", n_boot=2000, n_perm=10000, seed=0, level="segment"):
    pa, ya, ca = participant_cms(dfA, K, level)
    pb, yb, cb = participant_cms(dfB, K, level)
    common = np.intersect1d(pa, pb)
    if len(common) != len(pa) or len(common) != len(pb):
        raise ValueError("models were not evaluated on the same participants")
    diff = metrics_from_cm(ca.sum(0))[metric] - metrics_from_cm(cb.sum(0))[metric]
    rng = np.random.default_rng(seed)
    bd = []
    for _ in range(n_boot):
        i = _strat_boot_idx(ya, rng)
        bd.append(metrics_from_cm(ca[i].sum(0))[metric] - metrics_from_cm(cb[i].sum(0))[metric])
    perm = np.empty(n_perm)
    for j in range(n_perm):
        swap = rng.random(len(pa)) < 0.5
        A = np.where(swap[:, None, None], cb, ca).sum(0)
        B = np.where(swap[:, None, None], ca, cb).sum(0)
        perm[j] = metrics_from_cm(A)[metric] - metrics_from_cm(B)[metric]
    p = (np.sum(np.abs(perm) >= abs(diff) - 1e-12) + 1) / (n_perm + 1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return dict(metric=metric, level=level, difference=diff, ci_lo=lo, ci_hi=hi, p_perm=p, n_participants=len(pa))


def mcnemar_first_repeat(dfA, dfB):
    """Exact McNemar on segments of the first replicate; ignores participant clustering."""
    ra, rb = replicate_col(dfA).iloc[0], replicate_col(dfB).iloc[0]
    a = dfA[replicate_col(dfA) == ra].set_index("segment_id")
    b = dfB[replicate_col(dfB) == rb].set_index("segment_id")
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    ca = j["y_pred_a"] == j["y_true_a"]
    cb = j["y_pred_b"] == j["y_true_b"]
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(a_only_correct=n01, b_only_correct=n10, p_mcnemar_exact=p, n_segments=len(j))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
