"""Runs the complete revision analysis in order (works on Windows, macOS and Linux).

    python run_all.py              # everything (see README for run time)
    python run_all.py --no-deep    # skip the EEGNet family (fast; run it later with --only-deep)
    python run_all.py --quick      # 2 repeats, small bootstrap: a dress rehearsal to check your data load
Each step is skipped if its output already exists, so the script can be stopped and restarted.
"""
import argparse
import os
import subprocess
import sys

PY = sys.executable


def sh(args, done_marker=None):
    if done_marker and os.path.exists(done_marker):
        print(f"[skip] {' '.join(args)}  ({done_marker} exists)")
        return
    print("\n>>>", " ".join(args), flush=True)
    subprocess.run([PY, "-m"] + args, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-deep", action="store_true")
    ap.add_argument("--only-deep", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--with-ica", action="store_true", help="also run the (slow) ICA sensitivity analysis")
    a = ap.parse_args()
    q = ["--set", "cv.n_repeats=2", "--set", "stats.n_boot=300", "--set", "stats.n_perm=1000",
         "--set", "cv.deep_seeds=[0]",
         "--set", "models.vqc_sensitivity.n_layers=[1,2]", "--set", "models.vqc_sensitivity.seeds=[0]",
         "--set", "models.vqc_sensitivity.init=[\"uniform\"]"] if a.quick else []
    R = "results"
    deep = [] if a.no_deep else ["--deep"]

    sh(["tests.test_simulator"], f"{R}/kernel_equivalence_check.json")
    sh(["src.run", "manifest"], "data/manifest.csv")
    sh(["src.run", "preprocess", "--cache", "scalp"], "cache/scalp/segments.npy")
    sh(["src.run", "preprocess", "--cache", "bonn"], "cache/bonn/segments.npy")
    sh(["src.run", "feature-audit", "--cache", "scalp", "--tag", "main"], f"{R}/main/feature_audit/feature_statistics.csv")

    if a.only_deep:
        sh(["src.run", "experiments", "--cache", "scalp", "--tag", "main_deep", "--deep", "--models", "",
            "--tasks", "stage1_pooled,stage2_disorder_group,hierarchy_end_to_end"] + q)
        return

    # ---- main analysis: participant-disjoint, scalp only, all tasks, all feature models (+ EEGNet family)
    sh(["src.run", "experiments", "--cache", "scalp", "--tag", "main"] + deep + q, f"{R}/main/predictions/hierarchy_end_to_end.csv.gz")
    sh(["src.run", "vqc-sensitivity", "--cache", "scalp", "--tag", "main"] + q, f"{R}/main/vqc_sensitivity_stage1_pooled.csv")
    sh(["src.run", "noise", "--cache", "scalp", "--tag", "main"] + q, f"{R}/main/qsvm_noise_stage1_pooled.csv")
    # ---- Bonn, reported separately (no participant IDs; scalp controls vs intracranial patients)
    sh(["src.run", "experiments", "--cache", "bonn", "--tag", "bonn"] + q, f"{R}/bonn/predictions/bonn_scalp_normal_vs_intracranial_interictal.csv.gz")

    # ---- ablations (feature models; the core tasks only)
    core = "stage1_pooled,stage1_leave_one_source_out,stage2_disorder_group,source_id_from_controls"
    sh(["src.run", "experiments", "--cache", "scalp", "--tag", "abl_single_channel_F4", "--channels", "F4", "--tasks", core] + q,
       f"{R}/abl_single_channel_F4/predictions/source_id_from_controls.csv.gz")
    sh(["src.run", "experiments", "--cache", "scalp", "--tag", "abl_absolute_power", "--tasks", core,
        "--set", "features.power_mode=absolute"] + q, f"{R}/abl_absolute_power/predictions/source_id_from_controls.csv.gz")
    sh(["src.run", "experiments", "--cache", "scalp", "--tag", "abl_undersampling", "--tasks", "stage2_disorder_group,hierarchy_end_to_end",
        "--set", "cv.undersample_participants=true"] + q, f"{R}/abl_undersampling/predictions/hierarchy_end_to_end.csv.gz")
    variants = {
        "seg4096": ["--set", "preprocessing.segment_samples=4096", "--set", "preprocessing.max_segments_per_participant=10"],
        "seg1024": ["--set", "preprocessing.segment_samples=1024", "--set", "preprocessing.max_segments_per_participant=40"],
        "nocap": ["--set", "preprocessing.max_segments_per_participant=null"],
        "bipolar_reference": ["--set", "preprocessing.reference=bipolar"],
    }
    if a.with_ica:
        variants["ica"] = ["--set", "preprocessing.ica=true"]
    for name, s in variants.items():
        try:
            sh(["src.run", "preprocess", "--cache", f"scalp_{name}"] + s, f"cache/scalp_{name}/segments.npy")
            sh(["src.run", "experiments", "--cache", f"scalp_{name}", "--tag", f"abl_{name}", "--tasks", core] + s + q,
               f"{R}/abl_{name}/predictions/source_id_from_controls.csv.gz")
        except subprocess.CalledProcessError as e:
            print(f"!! ablation {name} failed ({e}); continuing")

    for tag in sorted(os.listdir(R)):
        if os.path.isdir(os.path.join(R, tag, "predictions")):
            sh(["src.run", "report", "--tag", tag] + q)
    print("\nDONE. Now run the benchmark (README step 4), then zip the results/ folder and send it back.")


if __name__ == "__main__":
    main()
