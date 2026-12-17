"""Recording -> fixed-length segments. One code path for every dataset; every dropped
recording or segment is logged with a reason in cache/<name>/preprocessing_log.csv."""
import json
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .data_io import STAGE2_GROUP, canonical_channel, load_recording


def bandpass(x, fs, lo, hi, order):
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def resample(x, fs, target):
    if abs(fs - target) < 1e-6:
        return x
    import mne
    return mne.filter.resample(x, up=target, down=fs, axis=-1, npad="auto", verbose="error")


def run_ica(x, names, fs, p):
    """ICA + ICLabel on the full montage (sensitivity analysis only)."""
    import mne
    from mne_icalabel import label_components
    info = mne.create_info(names, fs, "eeg")
    raw = mne.io.RawArray(x * 1e-6, info, verbose="error")
    montages = mne.channels.get_builtin_montages()
    raw.set_montage("colin27_1020" if "colin27_1020" in montages else "standard_1020", on_missing="ignore")
    fit = raw.copy().filter(1.0, 100.0 if fs > 200 else None, verbose="error").set_eeg_reference("average", verbose="error")
    # fit ICA on at most 120 s, decimated to <= 250 Hz: same decomposition quality for blink/muscle
    # removal, and bounded run time; the unmixing is then applied to the whole recording
    fit_short = fit.copy().crop(0, min(120.0, fit.times[-1]))
    dec = max(1, int(fs // 250))
    try:                                   # Picard (extended, non-orthogonal) = fast extended Infomax, as ICLabel expects
        import picard  # noqa: F401
        method, fit_params = "picard", dict(extended=True, ortho=False)
    except ImportError:
        method, fit_params = "infomax", dict(extended=True)
    ica = mne.preprocessing.ICA(n_components=p["ica_n_components"], method=method,
                                fit_params=fit_params, random_state=0, max_iter="auto", verbose="error")
    ica.fit(fit_short, decim=dec, verbose="error")
    lab = label_components(fit_short, ica, method="iclabel")
    drop = [i for i, (l, pr) in enumerate(zip(lab["labels"], lab["y_pred_proba"]))
            if l in p["ica_reject_labels"] and pr >= p["ica_reject_threshold"]]
    ica.exclude = drop
    ica.apply(raw, verbose="error")
    return raw.get_data() * 1e6, len(drop)


def segment_recording(row, cfg, single_channel_source):
    p = cfg["preprocessing"]
    x, names, fs = load_recording(row)
    log = dict(file=row["file"], participant_id=row["participant_id"], native_fs=fs,
               native_channels=len(names) if names else x.shape[0], ica_removed=None)
    if not single_channel_source:
        if names is None:
            raise ValueError("channel names unknown - set 'channels' in the participant CSV")
        canon = [canonical_channel(n) for n in names]
        if p["ica"] and x.shape[0] >= p["ica_min_channels"]:
            x, log["ica_removed"] = run_ica(x, list(names), fs, p)
        idx = []
        for c in p["common_channels"]:
            if c.upper() not in canon:
                raise ValueError(f"channel {c} missing (have {names})")
            idx.append(canon.index(c.upper()))
        x = x[idx]
    x = bandpass(x, fs, *p["bandpass"], p["filter_order"])
    x = resample(x, fs, p["target_fs"])
    fs = p["target_fs"]
    if x.shape[0] > 1 and p["reference"] == "common_average":
        x = x - x.mean(axis=0, keepdims=True)
    elif x.shape[0] > 1 and p["reference"] == "bipolar":
        x = x[:1] - x[1:2]                       # Fz - F4: removes the source-specific reference
    # windows of the recording to use: eyes-closed blocks (UNM), an explicit start/stop, or everything
    windows = [(0, x.shape[1])]
    iv = row.get("intervals")
    if isinstance(iv, str) and iv.strip():
        windows = [(int(float(a) * fs), min(int(float(b) * fs), x.shape[1]))
                   for a, b in (w.split("-") for w in iv.split(";"))]
    elif not pd.isna(row.get("start_s")) and str(row.get("start_s")).strip() not in ("", "nan"):
        a = int(float(row["start_s"]) * fs)
        b = int(float(row["stop_s"]) * fs) if str(row.get("stop_s")).strip() not in ("", "nan") else x.shape[1]
        windows = [(a, b)]
    L = p["segment_samples"]
    step = L - p["segment_overlap"]
    starts = [s0 for a, b in windows for s0 in range(a, b - L + 1, step)]   # segments never cross a window edge
    segs, kept, reasons = [], [], {"ptp": 0, "flat": 0}
    for s in starts:
        w = x[:, s:s + L]
        # Bonn segments were selected artefact-free by the dataset authors, and intracranial amplitudes exceed
        # scalp thresholds, so the amplitude rule applies to scalp recordings only
        if not single_channel_source and np.ptp(w, axis=1).max() > p["reject_ptp_uv"]:
            reasons["ptp"] += 1
            continue
        if w.std(axis=1).min() < p["reject_flat_std_uv"]:
            reasons["flat"] += 1
            continue
        segs.append(w.astype(np.float32))
        kept.append(s)
    cap = p["max_segments_per_participant"]
    if cap and len(segs) > cap:
        pick = np.unique(np.linspace(0, len(segs) - 1, cap).round().astype(int))
        segs = [segs[i] for i in pick]
        kept = [kept[i] for i in pick]
        log["capped_from"] = len(starts) - sum(reasons.values())
    log.update(n_windows=len(starts), rejected_ptp=reasons["ptp"], rejected_flat=reasons["flat"], kept=len(segs))
    return segs, kept, log


def preprocess(cfg, manifest, name, sources):
    """Writes cache/<name>/segments.npy (float32 [N, C, T]) and segments.csv."""
    out = os.path.join(cfg["paths"]["cache"], name)
    os.makedirs(out, exist_ok=True)
    m = manifest[manifest["source"].isin(sources)].reset_index(drop=True)
    single = set(sources) == {"bonn"}
    X, meta, logs = [], [], []
    for k, (_, row) in enumerate(m.iterrows(), 1):
        if p_ica := cfg["preprocessing"]["ica"]:
            print(f"  [{k}/{len(m)}] {row['participant_id']} (ICA)", flush=True)
        try:
            segs, starts, log = segment_recording(row, cfg, single)
        except Exception as e:  # logged, never silently dropped
            logs.append(dict(file=row["file"], participant_id=row["participant_id"], error=str(e), kept=0))
            print(f"  ! {row['file']}: {e}")
            continue
        logs.append(log)
        for k, (seg, s) in enumerate(zip(segs, starts)):
            X.append(seg)
            meta.append(dict(source=row["source"], participant_id=row["participant_id"], group=row["group"],
                             modality=row["modality"], participant_known=bool(row["participant_known"]),
                             file=row["file"], start_sample=s, seg_index=k))
    if not X:
        raise SystemExit(f"No segments produced for {name}; see {out}/preprocessing_log.csv")
    X = np.stack(X)
    meta = pd.DataFrame(meta)
    meta.insert(0, "segment_id", [f"{name}_{i:06d}" for i in range(len(meta))])
    meta["stage1"] = np.where(meta["group"] == "normal", "normal", "disorder")
    meta["stage2"] = meta["group"].map(STAGE2_GROUP).fillna("normal")
    np.save(os.path.join(out, "segments.npy"), X)
    meta.to_csv(os.path.join(out, "segments.csv"), index=False)
    pd.DataFrame(logs).to_csv(os.path.join(out, "preprocessing_log.csv"), index=False)
    with open(os.path.join(out, "preprocessing_config.json"), "w") as fh:
        json.dump(cfg["preprocessing"], fh, indent=2)
    summary = meta.groupby(["source", "group"]).agg(participants=("participant_id", "nunique"),
                                                     segments=("segment_id", "size"))
    summary.to_csv(os.path.join(out, "cohort_summary.csv"))
    print(summary.to_string())
    return X, meta
