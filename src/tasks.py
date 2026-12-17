"""Task definitions: which segments, which labels, which split.

Main analyses use the scalp-only cohort (ds004504, UNM PD, Mendeley ADHD), in which every
source contributes both patients and healthy controls, and are split by PARTICIPANT.
Bonn (no participant identifiers; scalp controls vs intracranial patients) is analysed
separately and labelled as such.
"""
import numpy as np

SCALP_SOURCES = ["ds004504", "unm_pd", "mendeley_adhd"]


def _labels(values, order):
    order = [o for o in order if o in set(values)]
    m = {o: i for i, o in enumerate(order)}
    return np.array([m[v] for v in values]), order


def define_tasks(meta, cache_name):
    """Return {task_name: dict(mask, y, classes, split, description)}."""
    T = {}
    if cache_name.startswith("bonn"):
        y, cls = _labels(meta["stage1"], ["normal", "disorder"])
        T["bonn_scalp_normal_vs_intracranial_interictal"] = dict(
            mask=np.ones(len(meta), bool), y=y, classes=cls, split="grouped",
            description="Bonn Z+O (scalp, healthy) vs N+F (intracranial, interictal). Participant IDs are not "
                        "published, so the split is effectively segment-level and modality is confounded with label.")
        nf = meta["file"].str.contains(r"[/\\]N[/\\]|[/\\]F[/\\]", regex=True).to_numpy()
        if nf.any():
            setlab = np.where(meta["file"].str.contains(r"[/\\]F[/\\]", regex=True), "F (epileptogenic zone)", "N (contralateral)")
            y2, c2 = _labels(setlab[nf], ["N (contralateral)", "F (epileptogenic zone)"])
            T["bonn_N_vs_F_within_intracranial"] = dict(
                mask=nf, y=y2, classes=c2, split="grouped",
                description="Within-modality control: both sets intracranial, same 5 patients.")
        return T

    scalp = meta["source"].isin(SCALP_SOURCES).to_numpy()
    y, cls = _labels(meta["stage1"][scalp], ["normal", "disorder"])
    T["stage1_pooled"] = dict(mask=scalp, y=y, classes=cls, split="grouped",
                              description="Normal vs disorder; every source contributes both classes.")
    for s in SCALP_SOURCES:
        m = (meta["source"] == s).to_numpy()
        if m.any() and meta.loc[m, "stage1"].nunique() == 2:
            ys, cs = _labels(meta["stage1"][m], ["normal", "disorder"])
            T[f"stage1_within_{s}"] = dict(mask=m, y=ys, classes=cs, split="grouped",
                                           description=f"Normal vs disorder within {s} only (no source confound).")
    T["stage1_leave_one_source_out"] = dict(mask=scalp, y=y, classes=cls, split="loso",
                                            description="Train on two sources, test on the held-out third.")
    dis = scalp & (meta["stage1"] == "disorder").to_numpy()
    y2, c2 = _labels(meta["stage2"][dis], ["neurodevelopmental", "neurodegenerative"])
    if len(c2) == 2:
        T["stage2_disorder_group"] = dict(mask=dis, y=y2, classes=c2, split="grouped",
                                          description="Neurodevelopmental vs neurodegenerative. Fully source-confounded: "
                                                      "ADHD comes only from Mendeley; read with the source-oracle row.")
    ds = (meta["source"] == "ds004504").to_numpy()
    adftd = ds & meta["group"].isin(["AD", "FTD"]).to_numpy()
    if adftd.any():
        y3, c3 = _labels(meta["group"][adftd], ["AD", "FTD"])
        T["ad_vs_ftd_within_ds004504"] = dict(mask=adftd, y=y3, classes=c3, split="grouped",
                                              description="Disease vs disease within one source and one montage.")
        y4, c4 = _labels(meta["group"][ds], ["normal", "AD", "FTD"])
        T["ds004504_cn_ad_ftd"] = dict(mask=ds, y=y4, classes=c4, split="grouped",
                                       description="Three-class within ds004504.")
    norm = scalp & (meta["group"] == "normal").to_numpy()
    y5, c5 = _labels(meta["source"][norm], SCALP_SOURCES)
    T["source_id_from_controls"] = dict(mask=norm, y=y5, classes=c5, split="grouped",
                                        description="Which dataset did a HEALTHY participant's segment come from? "
                                                    "Measures how identifiable each source is from EEG alone.")
    y6, c6 = _labels(meta["stage2"][scalp], ["normal", "neurodevelopmental", "neurodegenerative"])
    T["hierarchy_end_to_end"] = dict(mask=scalp, y=y6, classes=c6, split="grouped",
                                     description="Stage 1 -> stage 2 cascade on shared participant-disjoint folds; "
                                                 "stage-1 errors propagate.")
    return T
