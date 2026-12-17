"""Writes a small synthetic copy of the four datasets in their native layouts under
data_synthetic/, so the whole pipeline can be smoke-tested without the real data.
The numbers it produces mean nothing."""
import os
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
ROOT = sys.argv[1] if len(sys.argv) > 1 else "data_synthetic"


def eeg(n_ch, fs, seconds, theta_boost=1.0, scale=1.0):
    t = np.arange(int(fs * seconds)) / fs
    x = rng.standard_normal((n_ch, len(t))).cumsum(1) * 0.05
    x += 10 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6, (n_ch, 1)))
    x += 6 * theta_boost * np.sin(2 * np.pi * 6 * t + rng.uniform(0, 6, (n_ch, 1)))
    x += rng.standard_normal((n_ch, len(t))) * 5
    return x * scale


def ds004504():
    import mne
    base = os.path.join(ROOT, "ds004504")
    chans = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
    rows = []
    for i, g in enumerate(["C"] * 8 + ["A"] * 6 + ["F"] * 6):
        pid = f"sub-{i + 1:03d}"
        d = os.path.join(base, pid, "eeg")
        os.makedirs(d, exist_ok=True)
        x = eeg(19, 500, 240, theta_boost=1.0 if g == "C" else 2.0)
        raw = mne.io.RawArray(x * 1e-6, mne.create_info(chans, 500, "eeg"), verbose="error")
        mne.export.export_raw(os.path.join(d, f"{pid}_task-eyesclosed_eeg.set"), raw, fmt="eeglab", overwrite=True, verbose="error")
        rows.append(dict(participant_id=pid, Gender="M", Age=70, Group=g, MMSE=25))
    pd.DataFrame(rows).to_csv(os.path.join(base, "participants.tsv"), sep="\t", index=False)


def csv_source(name, groups, fs, n_ch_names, scale, fname, disorder):
    base = os.path.join(ROOT, name)
    os.makedirs(base, exist_ok=True)
    rows = []
    for i, g in enumerate(groups):
        f = f"s{i:02d}.csv"
        x = eeg(len(n_ch_names), fs, 200, theta_boost=1.0 if g == "normal" else 1.8, scale=scale)
        pd.DataFrame(x.T, columns=n_ch_names).to_csv(os.path.join(base, f), index=False)
        rows.append(dict(file=f, participant_id=f"{i:02d}", group=g, note="off medication" if g == "PD" else "eyes closed rest",
                         fs=fs, channels="", unit_scale_to_uv=1.0, start_s="", stop_s=""))
    pd.DataFrame(rows).to_csv(os.path.join(base, fname), index=False)


def mendeley_groups():
    """Real layout: FADHD/FC/MADHD/MC.mat, each a 1 x 11 cell of subjects x samples x 2 channels."""
    from scipy.io import savemat
    base = os.path.join(ROOT, "mendeley_adhd", "EEG")
    os.makedirs(base, exist_ok=True)
    dur = [30, 20, 20, 45, 15, 30, 30, 30, 30, 45, 45]
    for name, n, boost in [("FADHD", 4, 1.8), ("FC", 3, 1.0), ("MADHD", 4, 1.8), ("MC", 4, 1.0)]:
        cells = np.empty((1, 11), dtype=object)
        for c, d in enumerate(dur):
            cells[0, c] = np.stack([eeg(2, 256, d, boost).T for _ in range(n)])
        savemat(os.path.join(base, f"{name}.mat"), {name: cells})


def unm_ds003490():
    """Real layout of OpenNeuro ds003490: BIDS, task-Rest, eyes-open / eyes-closed blocks marked in events.tsv."""
    import mne
    base = os.path.join(ROOT, "unm_pd")
    chans = ["Fp1", "Fz", "F3", "F4", "Cz", "Pz", "O1", "O2"]
    rows = []
    for i, g in enumerate(["PD"] * 6 + ["CTL"] * 6):
        pid = f"sub-{i + 1:03d}"
        off = 1 + (i % 2) if g == "PD" else 1
        rows.append(dict(participant_id=pid, Original_ID=800 + i, Group=g,
                         sess1_Med=("OFF" if off == 1 else "ON") if g == "PD" else "n/a",
                         sess2_Med=("OFF" if off == 2 else "ON") if g == "PD" else "no s2", sex="Male", age=70))
        for ses in ([1, 2] if g == "PD" else [1]):
            d = os.path.join(base, pid, f"ses-{ses:02d}", "eeg")
            os.makedirs(d, exist_ok=True)
            x = eeg(len(chans), 500, 260, theta_boost=1.8 if g == "PD" else 1.0, scale=1.5)
            raw = mne.io.RawArray(x * 1e-6, mne.create_info(chans, 500, "eeg"), verbose="error")
            stem = os.path.join(d, f"{pid}_ses-{ses:02d}_task-Rest")
            mne.export.export_raw(stem + "_eeg.set", raw, fmt="eeglab", overwrite=True, verbose="error")
            ev = [dict(onset=0.0, duration="n/a", trial_type="STATUS", value="boundary")]
            for blk in range(4):                      # 60 s blocks, alternating closed / open
                kind = "Eyes Closed" if blk % 2 == 0 else "Eyes Open"
                for k in range(60):
                    ev.append(dict(onset=5 + 60 * blk + k, duration="n/a", trial_type=f"{kind}: Every 1000 ms",
                                   value="S  3" if kind == "Eyes Closed" else "S  1"))
            pd.DataFrame(ev).to_csv(stem + "_events.tsv", sep="\t", index=False)
    pd.DataFrame(rows).to_csv(os.path.join(base, "participants.tsv"), sep="\t", index=False)


def bonn():
    for s, boost in [("Z", 1), ("O", 1), ("N", 2), ("F", 2.5)]:
        d = os.path.join(ROOT, "bonn", s)
        os.makedirs(d, exist_ok=True)
        for i in range(20):
            np.savetxt(os.path.join(d, f"{s}{i + 1:03d}.txt"), eeg(1, 173.61, 4097 / 173.61, boost)[0][:4097], fmt="%.0f")


if __name__ == "__main__":
    ds004504()
    unm_ds003490()
    mendeley_groups()
    bonn()
    print("synthetic data written to", ROOT)
