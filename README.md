# Revision analysis: classical vs quantum ML for multi-source EEG

Reproducible re-analysis for the major revision of *"A Comparative Evaluation of Classical and Quantum Machine Learning for Multi-Source EEG-Based Neurological Disorder Classification"* (Scientific Reports). Every experiment the four reviewers asked for is one command. Every number in the revised paper comes from a file this package writes.

## What changed from the original analysis

| Original | Revised (this package) | Reviewer points |
|---|---|---|
| Segment-level 80/20 split, single hold-out | Participant-disjoint `StratifiedGroupKFold`, 5 folds × 5 repeats; overlap asserted in code; `split_manifest.csv` lists every participant in every fold | R1-1, R2-1, R3-1/22, R4-M1 |
| Disorder group = data source | Main cohort is scalp-only, and every source has both patients and controls. Within-source tasks, leave-one-source-out, a **dataset-identity oracle** and a **source classifier trained on healthy controls** | R1-2, R2-2, R3-2 |
| Bonn intracranial pooled with scalp EEG | Bonn removed from the main analysis and reported separately (it has no participant IDs and its classes differ in modality) | R1-3, R2-3, R3-3 |
| QSVM vs RBF-SVM on different inputs | **SVM with the Eq. (2) cosine kernel on the same 6 PCs** (Gram matrices, decisions, predictions and support vectors compared fold by fold). Factorial {RBF, cosine} × {all features, 6 PCs}. ZZ map with and without data-dependent entanglement | R1-5, R2-7/13, R3-11, R4-M2 |
| EEGNet (Keras) vs QEEGNet (PyTorch) | One PyTorch backbone with 6 heads: dense, bottleneck+linear, bottleneck+parameter-matched MLP, bottleneck+trigonometric, quantum without entanglement, full QEEGNet; same seeds, same early stopping | R1-4, R2-8, R3-12 |
| VQC 3-class rule unspecified | K-output read-out (s·⟨Z_k⟩, softmax, cross-entropy), plus the original ⟨Z_0⟩/MSE rule for binary tasks. Sensitivity grid: depth, initialisation, entanglement and seeds, with loss curves and gradient norms. Parameter-matched MLP twin | R2-9, R4-M2 |
| 130 vs 132 test segments | Every model scored on identical folds (same seed) | R1-7, R2-10, R3-14, R4-M4 |
| Stages evaluated separately | End-to-end cascade on shared folds (stage-1 errors propagate), plus a flat 3-class comparator | R1-9, R2-12, R3-15 |
| Wilson CIs on segments, no stored predictions | Every prediction stored. Participant-cluster bootstrap CIs, paired cluster-permutation tests with Holm correction, McNemar (labelled as ignoring clustering), participant-level aggregation | R1-8, R2-11, R4-M1 |
| "10 features" (9 listed), computed after z-scoring | 10 named features per channel, computed **before** z-scoring (see `src/features.py`); PCA explained variance logged | R1-6, R2-6, R3-8/9/10, R4-M3 |
| ICA on single-channel Bonn; channel reduction unstated | Fz + F4 for every source: the Mendeley files hold only two simultaneous channels per task, and cell 11 (eyes closed, 45 s) is Fz/F4. Native reference; bipolar Fz−F4 as a reference-free ablation. ICA/ICLabel only as an ablation on montages with ≥ 16 channels. Single-channel (F4) ablation | R2-5, R3-4/5/6 |
| 688 → 230 subsampling unexplained | No subsampling: class weights instead. Participant undersampling (keeping the AD/FTD/PD mix) runs as an ablation | R1-7, R2-4, R3-21/23, R4-M5 |
| Noiseless only | Finite shots (10²–10⁴) × global depolarising noise on the QSVM kernel | R3-18 |
| Mean latency | Per-stage latency distributions (median, IQR, p95), CPU and RSS, training time. Eq. (2) vs statevector vs PennyLane QSVM; identical script on workstation and Pi | R1-11, R2-14, R3-17 |
| Code "on request" | This repository (archived at Zenodo on acceptance) | R1-m16, R2-15, R3-19, R4-M6 |

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m tests.test_simulator      # must end with ALL CHECKS PASSED
```

The test checks the in-house statevector simulator against PennyLane `default.qubit` (states, kernels, ZZ map, SEL head, VQC ansatz, gradients). It also reproduces the 400-pair check of Eq. (2) and writes `results/kernel_equivalence_check.json`.

## 2. Put the data in place

```
data/
  ds004504/        OpenNeuro ds004504 as downloaded (participants.tsv, sub-001/eeg/...)
  unm_pd/          OpenNeuro ds003490 as downloaded (participants.tsv, sub-001/ses-01/eeg/...)
  mendeley_adhd/   the Mendeley ADHD download (FADHD.mat, FC.mat, MADHD.mat, MC.mat)
  bonn/Z/ bonn/O/ bonn/N/ bonn/F/    the Bonn text files (Z001.txt ...); set S is not used
```

* **ds004504**: `pip install openneuro-py` then `openneuro-py download --dataset ds004504 --target-dir data/ds004504`. Write down the dataset version shown on the OpenNeuro page; the paper needs it.
* **UNM PD**: `openneuro-py download --dataset ds003490 --target-dir data/unm_pd` (Cavanagh lab, UNM). It is read automatically: the OFF-medication session for each patient, the single session for each control, and only the eyes-closed blocks marked in `events.tsv`.
* **Mendeley ADHD** (doi:10.17632/6k4g25fhzg.1): unzip anywhere under `data/mendeley_adhd/`. The four group files (FADHD, FC, MADHD, MC) are read automatically: cell 11 (eyes closed, Fz/F4, 45 s), with the corrupted subject FADHD-7 excluded. No CSV is needed.
* **Bonn**: unzip sets Z, O, N and F into the four folders.

Run `python -m src.run manifest` again. It prints participants per source and group. Check them against Table 4 of the paper.

## 3. Run everything

```bash
python run_all.py --quick --no-deep   # first: a dress rehearsal (~1 h) that proves your data load
python run_all.py --no-deep           # full feature/kernel analysis + ablations
python run_all.py --only-deep         # the six EEGNet variants (use a GPU if you can)
```

`run_all.py` skips steps whose output already exists, so you can stop and restart it.

Rough run times on a 4-core laptop CPU: the feature, kernel, VQC and ablation part takes 4–8 h. The EEGNet family takes 1–2 days on CPU and 2–4 h on one GPU; a Google Colab GPU works.

## 4. Benchmark (workstation, then Raspberry Pi 4)

```bash
OMP_NUM_THREADS=1 python -m src.benchmark --cache scalp --save-models bench_models --deep
# copy this folder and bench_models/ to the Pi, install requirements, then on the Pi:
OMP_NUM_THREADS=1 python -m src.benchmark --load-models bench_models
```

On Windows PowerShell, set the variable first: `$env:OMP_NUM_THREADS=1`.

## 5. Send the results back

Zip and send:

* the whole `results/` folder;
* `cache/*/cohort_summary.csv`, `cache/*/preprocessing_log.csv` and `cache/*/segments.csv` (segment boundaries).

Do **not** send the `segments.npy` files: they are large and not needed.

The response letter and the revised manuscript are then written from `results/*/report/`.

## 6. Outputs

`results/<tag>/`:

* `config_used.json` and `environment.json`: every setting, and the software and hardware versions.
* `split_manifest.csv`: participant IDs per repeat, fold and partition.
* `predictions/<task>.csv.gz`: every test prediction (true label, predicted label, scores, participant, fold, seed).
* `logs/<task>/*.json`: selected C and γ, parameter counts, epochs, training curves, train-set accuracy, timings.
* `kernel_equivalence_<task>.csv`: QSVM vs the Eq. (2) cosine-kernel SVM, fold by fold.
* `vqc_sensitivity_*.csv`, `vqc_training_curves_*.csv.gz` and `qsvm_noise_*.csv`.
* `report/`: manuscript tables (CSV and LaTeX), figures, paired comparisons and the hyper-parameter summary.

## 7. Where the decisions are documented

* `src/config.py`: every hyper-parameter, grid and seed.
* `src/features.py`: exact feature definitions.
* `src/tasks.py`: which segments and labels each task uses, and why.
* `src/quantum_sim.py`: circuit definitions.
* `src/stats.py`: inference methods.

## 8. Archive

This repository holds the code only; the datasets are downloaded from their public sources (section 2). It will be archived at Zenodo with a DOI on acceptance of the paper.
