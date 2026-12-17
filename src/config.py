"""Single source of truth for every setting used in the revised analysis.

Every value here is written into results/<run>/config_used.json at the start of a
run, so the manuscript's hyper-parameter table can be generated from the run itself.
Override any value from the command line with  --set key=value  (dotted keys allowed,
e.g. --set cv.n_repeats=2).
"""
import copy
import json

CONFIG = {
    "seed": 20261209,
    "paths": {
        "data_root": "data",            # raw datasets live under data/<source>/
        "manifest": "data/manifest.csv",
        "cache": "cache",               # preprocessed segments
        "results": "results",
    },
    # ------------------------------------------------------------------ signals
    "preprocessing": {
        # The Mendeley ADHD recordings contain only two simultaneous channels per task (cell 11 of each
        # group file: eyes closed, Fz + F4, 45 s), so the common montage is Fz + F4 for every source.
        "common_channels": ["Fz", "F4"],
        "single_channel": "F4",                               # single-channel ablation
        "mendeley_cell": 11,                                  # 1-based cell: eyes closed, Fz/F4, 45 s
        "mendeley_channels": ["Fz", "F4"],
        "mendeley_fs": 256.0,
        "mendeley_exclude": {"FADHD": [7]},                   # corrupted per the dataset description
        "bandpass": [0.5, 40.0],
        "filter_order": 4,              # Butterworth order, applied forward-backward (zero phase, effective order 8)
        "target_fs": 173.61,            # Bonn native rate; others resampled with FFT-based mne.filter.resample
        "reference": "native",          # native reference of each source (a two-channel common average would make the
                                        # channels mirror images); "bipolar" = Fz - F4, reference-free (sensitivity)
        "segment_samples": 2048,        # 2048 / 173.61 Hz = 11.80 s: three segments from each 45 s Mendeley recording
                                        # (Bonn files of 4097 samples give two; 4096-sample segments = sensitivity analysis)
        "segment_overlap": 0,
        "max_segments_per_participant": 20,   # evenly spaced; None = keep all (sensitivity analysis)
        "reject_ptp_uv": 400.0,         # drop a segment if any channel exceeds this peak-to-peak amplitude
        "reject_flat_std_uv": 0.5,      # or if any channel is flat
        "ica": False,                   # sensitivity: ICA + ICLabel on montages with >= ica_min_channels
        "ica_min_channels": 16,
        "ica_reject_labels": ["eye blink", "muscle artifact"],
        "ica_reject_threshold": 0.8,
        "ica_n_components": 15,
    },
    "features": {
        # ten features per channel, computed on the filtered, re-referenced signal in microvolts,
        # BEFORE any per-segment z-scoring (z-scoring is applied only to the EEGNet inputs)
        "names": ["log_var", "skewness", "kurtosis", "spectral_entropy",
                  "hjorth_mobility", "hjorth_complexity",
                  "rel_delta", "rel_theta", "rel_alpha", "rel_beta"],
        "bands": {"delta": [0.5, 4.0], "theta": [4.0, 8.0], "alpha": [8.0, 13.0], "beta": [13.0, 30.0]},
        "total_band": [0.5, 40.0],
        "welch_nperseg": 512,           # 2.95 s Hann window
        "welch_noverlap": 256,          # 50 %
        "welch_nfft": 512,
        "power_mode": "relative",       # "absolute" = log10 band power in uV^2 (ablation)
    },
    # ------------------------------------------------------------------ evaluation
    "cv": {
        "n_splits": 5,                  # outer StratifiedGroupKFold, grouped by participant
        "n_repeats": 5,                 # feature/kernel models
        "deep_repeats": 1,              # EEGNet family (expensive)
        "deep_seeds": [0, 1, 2],
        "inner_splits": 3,              # grouped inner CV for hyper-parameter search
        "val_fraction": 0.2,            # grouped validation split (participants) for early stopping
        "selection_metric": "balanced_accuracy",
        "undersample_participants": False,   # ablation: balance classes by dropping training participants
    },
    "stats": {
        "n_boot": 2000,
        "n_perm": 10000,
        "alpha": 0.05,
    },
    # ------------------------------------------------------------------ models
    "models": {
        "n_qubits": 6,
        "C_grid": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
        "gamma_grid": [0.001, 0.01, 0.1, 1.0, 10.0],
        "rf": {"n_estimators": 200, "max_depth": None, "max_features": "sqrt", "class_weight": "balanced"},
        "qsvm": {"embedding_axis": "Y", "n_entangling_layers": 2, "entangler_seed": 7},
        "zz": {"reps": 2, "pairs": "all"},
        "vqc": {"n_layers": 2, "lr": 0.01, "batch_size": 32, "max_epochs": 100, "patience": 10,
                "init": "uniform", "entangle": True},
        "vqc_sensitivity": {"n_layers": [1, 2, 4, 8], "init": ["uniform", "small"], "entangle": [True, False],
                            "seeds": [0, 1, 2]},
        "mlp_twin_hidden": 3,
        "eegnet": {"F1": 8, "D": 2, "F2": 16, "kern_length": 64, "dropout": 0.25,
                   "lr": 0.001, "batch_size": 32, "max_epochs": 100, "patience": 10},
        "eegnet_heads": ["dense", "bneck_linear", "bneck_mlp", "bneck_trig", "q_noent", "q_sel"],
        "q_head_layers": 2,
    },
    "noise": {"shots": [100, 1000, 10000], "depolarizing": [0.0, 0.01, 0.05, 0.1]},
    "benchmark": {"warmup": 20, "repeats": 200, "threads": 1},
}


def _set(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d[k]
    try:
        value = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        pass
    d[keys[-1]] = value


def get_config(overrides=None):
    cfg = copy.deepcopy(CONFIG)
    for item in overrides or []:
        key, _, val = item.partition("=")
        _set(cfg, key, val)
    return cfg
