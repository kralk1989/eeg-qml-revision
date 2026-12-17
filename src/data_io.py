"""Manifest building and raw-file loading for the four public datasets.

The manifest (data/manifest.csv) has one row per recording:
    source, participant_id, group, file, modality, participant_known,
    fs, channels, unit_scale_to_uv, start_s, stop_s, note
group is one of: normal, ADHD, AD, FTD, PD, epileptic.

ds004504 and Bonn are built automatically. UNM and Mendeley need a small CSV that
you fill in once (templates are written for you by `python -m src.run manifest`),
because their file names do not encode diagnosis in a documented, stable way.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

MANIFEST_COLUMNS = ["source", "participant_id", "group", "file", "modality", "participant_known",
                    "fs", "channels", "unit_scale_to_uv", "start_s", "stop_s", "note", "subject_index", "cell", "intervals"]

STAGE2_GROUP = {"ADHD": "neurodevelopmental", "AD": "neurodegenerative", "FTD": "neurodegenerative",
                "PD": "neurodegenerative", "epileptic": "epileptic"}


# ----------------------------------------------------------------------------- manifests
def build_ds004504(root):
    base = os.path.join(root, "ds004504")
    tsv = os.path.join(base, "participants.tsv")
    if not os.path.exists(tsv):
        print(f"[ds004504] {tsv} not found - skipped")
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    parts = pd.read_csv(tsv, sep="\t")
    gmap = {"A": "AD", "F": "FTD", "C": "normal"}
    rows = []
    for _, r in parts.iterrows():
        pid = r["participant_id"]
        files = glob.glob(os.path.join(base, pid, "eeg", f"{pid}_task-eyesclosed_eeg.set"))
        if not files:
            print(f"[ds004504] no EEG file for {pid}")
            continue
        rows.append(dict(source="ds004504", participant_id=f"ds004504_{pid}", group=gmap[r["Group"]],
                         file=files[0], modality="scalp", participant_known=True, note="eyes closed"))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def build_bonn(root):
    base = os.path.join(root, "bonn")
    rows = []
    sets = {"Z": ("normal", "scalp"), "O": ("normal", "scalp"),
            "N": ("epileptic", "intracranial"), "F": ("epileptic", "intracranial")}
    for s, (group, modality) in sets.items():
        # set N ships as .TXT; Windows globbing is case-insensitive, so de-duplicate case-insensitively
        found = glob.glob(os.path.join(base, s, "*.txt")) + glob.glob(os.path.join(base, s, "*.TXT"))
        files = sorted({os.path.normcase(os.path.abspath(f)): f for f in found}.values())
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0]
            # Bonn does not publish which of the 5 volunteers / 5 patients produced each segment,
            # so every segment gets its own pseudo-participant and Bonn is analysed separately.
            rows.append(dict(source="bonn", participant_id=f"bonn_{stem}", group=group, file=f,
                             modality=modality, participant_known=False, fs=173.61, channels="EEG",
                             unit_scale_to_uv=1.0, note=f"set {s}"))
    if not rows:
        print(f"[bonn] no files under {base}/{{Z,O,N,F}}/ - skipped")
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _user_table(root, source, fname, template_rows):
    path = os.path.join(root, source, fname)
    if os.path.exists(path):
        t = pd.read_csv(path)
        t["source"] = source
        t["modality"] = "scalp"
        t["participant_known"] = True
        t["participant_id"] = source + "_" + t["participant_id"].astype(str)
        t["file"] = [f if os.path.isabs(f) else os.path.join(root, source, f) for f in t["file"]]
        return t.reindex(columns=MANIFEST_COLUMNS)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmpl = path.replace(".csv", "_TEMPLATE.csv")
    pd.DataFrame(template_rows).to_csv(tmpl, index=False)
    print(f"[{source}] {path} not found. A template was written to {tmpl}: fill it in, "
          f"save it as {os.path.basename(path)} and re-run.")
    return pd.DataFrame(columns=MANIFEST_COLUMNS)


def eyes_closed_intervals(events_tsv, gap_s=2.5, marker_s=1.0):
    """Eyes-closed blocks from a BIDS events.tsv whose trial_type contains 'closed' (one marker per second).
    Consecutive markers less than gap_s apart form one block [first onset, last onset + marker_s]."""
    ev = pd.read_csv(events_tsv, sep="\t")
    on = np.sort(ev.loc[ev["trial_type"].astype(str).str.contains("closed", case=False), "onset"].astype(float).to_numpy())
    if len(on) == 0:
        return []
    blocks, a, prev = [], on[0], on[0]
    for t in on[1:]:
        if t - prev > gap_s:
            blocks.append((a, prev + marker_s))
            a = t
        prev = t
    blocks.append((a, prev + marker_s))
    return blocks


def build_unm(root):
    """UNM Parkinson's resting EEG, OpenNeuro ds003490 (BIDS): PD patients' OFF-medication session,
    controls' single session; only the eyes-closed blocks marked in events.tsv are used."""
    base = os.path.join(root, "unm_pd")
    tsv = os.path.join(base, "participants.tsv")
    if not os.path.exists(tsv):
        print(f"[unm_pd] {tsv} not found - skipped")
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    parts = pd.read_csv(tsv, sep="\t", dtype=str)
    rows = []
    for _, r in parts.iterrows():
        pid, grp = r["participant_id"], str(r["Group"]).strip().upper()
        if grp == "PD":
            sess = [k for k in (1, 2) if str(r.get(f"sess{k}_Med", "")).strip().upper() == "OFF"]
            if not sess:
                print(f"[unm_pd] {pid}: no OFF-medication session - skipped")
                continue
            ses, group = sess[0], "PD"
        elif grp in ("CTL", "CONTROL", "HC"):
            ses, group = 1, "normal"
        else:
            continue
        stem = os.path.join(base, pid, f"ses-{ses:02d}", "eeg", f"{pid}_ses-{ses:02d}_task-Rest")
        if not os.path.exists(stem + "_eeg.set"):
            print(f"[unm_pd] {pid}: {stem}_eeg.set not found - skipped")
            continue
        iv = eyes_closed_intervals(stem + "_events.tsv") if os.path.exists(stem + "_events.tsv") else []
        if not iv:
            print(f"[unm_pd] {pid}: no eyes-closed markers - skipped")
            continue
        rows.append(dict(source="unm_pd", participant_id=f"unm_pd_{pid}", group=group, file=stem + "_eeg.set",
                         modality="scalp", participant_known=True,
                         note=f"ses-{ses:02d}" + (" OFF medication" if group == "PD" else ""),
                         intervals=";".join(f"{a:.3f}-{b:.3f}" for a, b in iv)))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def build_mendeley(root, cfg):
    """Mendeley ADHD dataset: four group files (FADHD, FC, MADHD, MC), each a 1 x 11 cell array of
    subjects x samples x 2-channel arrays. One manifest row per subject, for the configured cell."""
    from scipy.io import loadmat
    p = cfg["preprocessing"]
    base = os.path.join(root, "mendeley_adhd")
    groups = {"FADHD": "ADHD", "MADHD": "ADHD", "FC": "normal", "MC": "normal"}
    rows = []
    for f in sorted(glob.glob(os.path.join(base, "**", "*.mat"), recursive=True)):
        stem = os.path.splitext(os.path.basename(f))[0].upper()
        if stem not in groups:
            continue
        cells = _mendeley_cells(f)
        n_subj = cells.flat[p["mendeley_cell"] - 1].shape[0]
        excl = set(p["mendeley_exclude"].get(stem, []))
        for i in range(n_subj):
            if i + 1 in excl:
                continue
            rows.append(dict(source="mendeley_adhd", participant_id=f"mendeley_adhd_{stem}{i + 1:02d}",
                             group=groups[stem], file=f, modality="scalp", participant_known=True,
                             fs=p["mendeley_fs"], channels=";".join(p["mendeley_channels"]), unit_scale_to_uv=1.0,
                             note=f"cell {p['mendeley_cell']} (eyes closed)", subject_index=i, cell=p["mendeley_cell"]))
    if not rows:
        print(f"[mendeley_adhd] no FADHD/FC/MADHD/MC .mat files under {base} - skipped")
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def build_manifest(cfg):
    root = cfg["paths"]["data_root"]
    parts = [build_ds004504(root), build_unm(root), build_mendeley(root, cfg), build_bonn(root)]
    m = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) \
        else pd.DataFrame(columns=MANIFEST_COLUMNS)
    bad = m["group"].astype(str).str.startswith("FILL") | m["participant_id"].astype(str).str.endswith("FILL")
    if bad.any():
        raise SystemExit(f"{bad.sum()} manifest rows still contain FILL placeholders - complete the CSVs first.")
    allowed = {"normal", "ADHD", "AD", "FTD", "PD", "epileptic"}
    unknown = set(m["group"]) - allowed
    if unknown:
        raise SystemExit(f"Unknown group labels in manifest: {unknown}. Allowed: {sorted(allowed)}")
    os.makedirs(os.path.dirname(cfg["paths"]["manifest"]), exist_ok=True)
    m.to_csv(cfg["paths"]["manifest"], index=False)
    print(m.groupby(["source", "group"]).participant_id.nunique().rename("participants").to_string())
    return m


# ----------------------------------------------------------------------------- loading
_PREFIX = re.compile(r"^(EEG\s+)", re.I)
_SUFFIX = re.compile(r"(-REF|-LE|-AVG|-A1|-A2|-M1|-M2|-CPZ)$", re.I)


def canonical_channel(name):
    n = _SUFFIX.sub("", _PREFIX.sub("", str(name).strip()))
    return n.upper()


def _isnan(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "nan")


_MCACHE = {}


def _mendeley_cells(f):
    if f not in _MCACHE:
        from scipy.io import loadmat
        m = loadmat(f)
        _MCACHE.clear()
        _MCACHE[f] = m[[k for k in m if not k.startswith("__")][0]]
    return _MCACHE[f]


def load_recording(row):
    """Return data (n_channels, n_times) in microvolts, channel names, sampling rate."""
    f = row["file"]
    ext = os.path.splitext(f)[1].lower()
    scale = 1.0 if _isnan(row.get("unit_scale_to_uv")) else float(row["unit_scale_to_uv"])
    fs_override = None if _isnan(row.get("fs")) else float(row["fs"])
    chans_override = None if _isnan(row.get("channels")) else [c.strip() for c in str(row["channels"]).split(";")]

    if row["source"] == "mendeley_adhd" and not _isnan(row.get("subject_index")):
        cells = _mendeley_cells(f)
        x = np.asarray(cells.flat[int(row["cell"]) - 1][int(row["subject_index"])], dtype=float)  # samples x 2
        return x.T * scale, chans_override, fs_override

    if row["source"] == "bonn":
        x = np.loadtxt(f, dtype=float)[None, :]
        return x * scale, ["EEG"], 173.61

    if ext in (".set", ".vhdr", ".edf", ".bdf", ".fif", ".gdf", ".cnt"):
        import mne
        raw = mne.io.read_raw(f, preload=True, verbose="error")
        raw.pick("eeg")
        return raw.get_data() * 1e6, raw.ch_names, raw.info["sfreq"]

    if ext == ".mat":
        from scipy.io import loadmat
        try:
            import mne
            raw = mne.io.read_raw_eeglab(f, preload=True, verbose="error")
            raw.pick("eeg")
            return raw.get_data() * 1e6, raw.ch_names, raw.info["sfreq"]
        except Exception:
            pass
        mat = loadmat(f, simplify_cells=True)
        if "EEG" in mat and isinstance(mat["EEG"], dict):
            eeg = mat["EEG"]
            data = np.asarray(eeg["data"], dtype=float)
            if data.ndim == 3:                      # epoched EEGLAB struct -> concatenate epochs
                data = data.reshape(data.shape[0], -1, order="F")
            locs = eeg.get("chanlocs", [])
            names = [c["labels"] for c in locs] if isinstance(locs, (list, np.ndarray)) and len(locs) else chans_override
            return data * scale, names, float(eeg["srate"])
        arrays = {k: v for k, v in mat.items() if isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype.kind in "fiu"}
        if not arrays:
            raise ValueError(f"No 2-D numeric array found in {f}")
        data = np.asarray(max(arrays.values(), key=lambda a: a.size), dtype=float)
        if chans_override and data.shape[1] == len(chans_override) and data.shape[0] != len(chans_override):
            data = data.T
        if fs_override is None:
            raise ValueError(f"{f}: set fs in the participant CSV")
        return data * scale, chans_override, fs_override

    if ext in (".csv", ".txt", ".tsv"):
        sep = "\t" if ext == ".tsv" else None
        df = pd.read_csv(f, sep=sep, engine="python")
        numeric_header = all(re.fullmatch(r"-?[\d.eE+-]+", str(c)) for c in df.columns)
        if numeric_header:
            df = pd.read_csv(f, sep=sep, engine="python", header=None)
            names = chans_override
        else:
            names = list(df.columns)
        df = df.select_dtypes("number")
        if names is not None and len(names) != df.shape[1]:
            names = list(df.columns) if not numeric_header else chans_override
        if fs_override is None:
            raise ValueError(f"{f}: set fs in the participant CSV")
        return df.to_numpy(float).T * scale, names, fs_override

    raise ValueError(f"Unsupported file type: {f}")
