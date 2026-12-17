"""Feature-based models: classical baselines, matched classical controls and the quantum models.

Every model exposes  fit(F, y, groups) -> self  and  predict(F) -> (y_pred, scores[N, K]).
All transformations (standardisation, PCA, [0, pi] scaling) are fitted on the training
participants of the current fold only; hyper-parameters are chosen by an inner
participant-grouped CV on those same training participants.
"""
import time

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import quantum_sim as qs


# ----------------------------------------------------------------------------- input pipelines
class InputPipeline:
    """'full': standardised 10 x C features.  'pca6': standardise -> PCA(n_qubits) -> min-max to [0, pi]
    using training min/max; test values are clipped to [0, pi].  'full_pi': standardise -> min-max [0, pi]."""

    def __init__(self, kind, n_components=6):
        self.kind, self.k = kind, n_components

    def fit(self, F):
        self.sc = StandardScaler().fit(F)
        Z = self.sc.transform(F)
        if self.kind == "pca6":
            self.pca = PCA(self.k, random_state=0).fit(Z)
            Z = self.pca.transform(Z)
        if self.kind in ("pca6", "full_pi"):
            self.lo, self.hi = Z.min(0), Z.max(0)
        return self

    def transform(self, F):
        Z = self.sc.transform(F)
        if self.kind == "pca6":
            Z = self.pca.transform(Z)
        if self.kind in ("pca6", "full_pi"):
            Z = np.clip((Z - self.lo) / (self.hi - self.lo + 1e-12), 0, 1) * np.pi
        return Z

    def info(self):
        d = {"input": self.kind}
        if self.kind == "pca6":
            d["pca_explained_variance_ratio"] = self.pca.explained_variance_ratio_.round(4).tolist()
            d["pca_cumulative"] = float(self.pca.explained_variance_ratio_.sum())
        return d


def _scores_binary(d):
    return np.stack([-d, d], 1) if d.ndim == 1 else d


def _inner_cv(y, groups, n_splits, seed):
    n = min(n_splits, len(np.unique(groups)))
    return list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


# ----------------------------------------------------------------------------- kernel SVMs
class KernelSVM:
    """SVM with a precomputed kernel. kernel in {rbf, cosine, qsvm, zz, zz_noent}."""

    def __init__(self, kernel, input_kind, cfg, seed, noise=None):
        self.kernel, self.cfg, self.seed, self.noise = kernel, cfg, seed, noise
        self.pipe = InputPipeline(input_kind, cfg["models"]["n_qubits"])
        m = cfg["models"]
        self.gammas = m["gamma_grid"] if kernel == "rbf" else [None]
        self.Cs = m["C_grid"]
        self.W = qs.fixed_sel_weights(m["qsvm"]["n_entangling_layers"], m["n_qubits"], m["qsvm"]["entangler_seed"])
        self.log = {}

    def _states(self, Z):
        if self.kernel == "qsvm":
            return qs.qsvm_states(Z, self.W, self.cfg["models"]["qsvm"]["embedding_axis"])
        if self.kernel == "qsvm_orig":
            return qs.ladder_rz_states(Z, 1)
        if self.kernel == "zz":
            return qs.zz_states(Z, self.cfg["models"]["zz"]["reps"], True)
        if self.kernel == "zz_noent":
            return qs.zz_states(Z, self.cfg["models"]["zz"]["reps"], False)
        return None

    def _K(self, A, B, gamma, SA=None, SB=None):
        if self.kernel == "rbf":
            d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
            return np.exp(-gamma * np.clip(d, 0, None))
        if self.kernel == "cosine":
            return qs.cosine_product_kernel(A, B)
        return qs.fidelity_kernel(SA, SB)

    def fit(self, F, y, groups):
        t0 = time.perf_counter()
        Z = self.pipe.fit(F).transform(F)
        self.Ztr = Z
        self.Str = self._states(Z)
        folds = _inner_cv(y, groups, self.cfg["cv"]["inner_splits"], self.seed)
        best = (-1, None, None)
        for g in self.gammas:
            K = self._K(Z, Z, g, self.Str, self.Str)
            if self.noise:
                K = qs.psd_project(qs.noisy_kernel(K, rng=np.random.default_rng(self.seed), symmetric=True, **self.noise))
            for C in self.Cs:
                s = []
                for tr, va in folds:
                    clf = SVC(C=C, kernel="precomputed", class_weight="balanced").fit(K[np.ix_(tr, tr)], y[tr])
                    s.append(balanced_accuracy_score(y[va], clf.predict(K[np.ix_(va, tr)])))
                if np.mean(s) > best[0]:
                    best = (np.mean(s), C, g)
        _, self.C, self.gamma = best
        self.Ktr = self._K(Z, Z, self.gamma, self.Str, self.Str)
        if self.noise:
            self.Ktr = qs.psd_project(qs.noisy_kernel(self.Ktr, rng=np.random.default_rng(self.seed), symmetric=True, **self.noise))
        self.clf = SVC(C=self.C, kernel="precomputed", class_weight="balanced").fit(self.Ktr, y)
        self.log.update(self.pipe.info(), C=self.C, gamma=self.gamma, inner_bacc=best[0],
                        n_support=int(self.clf.n_support_.sum()), train_seconds=time.perf_counter() - t0)
        return self

    def test_kernel(self, F):
        Z = self.pipe.transform(F)
        K = self._K(Z, self.Ztr, self.gamma, self._states(Z), self.Str)
        if self.noise:
            K = qs.noisy_kernel(K, rng=np.random.default_rng(self.seed + 1), **self.noise)
        return K

    def predict(self, F):
        K = self.test_kernel(F)
        return self.clf.predict(K), _scores_binary(self.clf.decision_function(K))


# ----------------------------------------------------------------------------- other classical models
class SklearnModel:
    def __init__(self, kind, input_kind, cfg, seed):
        self.kind, self.cfg, self.seed = kind, cfg, seed
        self.pipe = InputPipeline(input_kind, cfg["models"]["n_qubits"])
        self.log = {}

    def fit(self, F, y, groups):
        t0 = time.perf_counter()
        Z = self.pipe.fit(F).transform(F)
        if self.kind == "rf":
            self.clf = RandomForestClassifier(random_state=self.seed, n_jobs=-1, **self.cfg["models"]["rf"])
        else:
            self.clf = LogisticRegression(max_iter=5000, class_weight="balanced")
        self.clf.fit(Z, y)
        self.log.update(self.pipe.info(), train_seconds=time.perf_counter() - t0)
        return self

    def predict(self, F):
        Z = self.pipe.transform(F)
        return self.clf.predict(Z), self.clf.predict_proba(Z)


# ----------------------------------------------------------------------------- VQC and its classical twin
class _VQCNet(torch.nn.Module):
    def __init__(self, n, L, K, init, entangle, readout):
        super().__init__()
        scale = 2 * np.pi if init == "uniform" else 0.1
        w = torch.rand(L, n, 2) * scale - (scale / 2 if init == "uniform" else 0)
        if init == "small":
            w = torch.randn(L, n, 2) * 0.1
        self.w = torch.nn.Parameter(w)
        self.scale = torch.nn.Parameter(torch.tensor(3.0))
        self.K, self.entangle, self.readout = K, entangle, readout

    def forward(self, x):
        e = qs.t_expval_z(qs.t_vqc_layers(qs.t_embed(x), self.w, self.entangle))
        if self.readout == "z0_mse":          # original-style binary model: <Z_0> in [-1, 1]
            return e[:, 0]
        return self.scale * e[:, : self.K]    # logits = s * <Z_k>, k < K, softmax cross-entropy


class _MLPTwin(torch.nn.Module):
    def __init__(self, n, hidden, K):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, K))

    def forward(self, x):
        return self.net(x)


def n_params(module):
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


class TorchTabular:
    """VQC (fully specified) or its parameter-matched classical MLP twin on the 6 PCs.
    readout: 'softmax_z' (K outputs <Z_0..Z_{K-1}> x trainable scale, cross-entropy) or
             'z0_mse' (binary only, the original specification: <Z_0> vs +-1 targets, MSE, sign threshold 0)."""

    def __init__(self, kind, cfg, seed, n_layers=None, init=None, entangle=None, readout="softmax_z"):
        v = cfg["models"]["vqc"]
        self.kind, self.cfg, self.seed = kind, cfg, seed
        self.L = n_layers or v["n_layers"]
        self.init = init or v["init"]
        self.entangle = v["entangle"] if entangle is None else entangle
        self.readout = readout
        self.pipe = InputPipeline("pca6", cfg["models"]["n_qubits"])
        self.log = {}

    def _make(self, K):
        n = self.cfg["models"]["n_qubits"]
        if self.kind == "vqc":
            return _VQCNet(n, self.L, K, self.init, self.entangle, self.readout)
        return _MLPTwin(n, self.cfg["models"]["mlp_twin_hidden"], K)

    def _loss(self, out, y, wts):
        if self.readout == "z0_mse":
            t = 2.0 * y.float() - 1.0
            return (wts[y] * (out - t) ** 2).mean()
        return torch.nn.functional.cross_entropy(out, y, weight=wts)

    def fit(self, F, y, groups):
        from sklearn.model_selection import GroupShuffleSplit
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        v = self.cfg["models"]["vqc"]
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        Z = self.pipe.fit(F).transform(F)
        tr, va = next(GroupShuffleSplit(1, test_size=self.cfg["cv"]["val_fraction"], random_state=self.seed)
                      .split(Z, y, groups))
        Xt, yt = torch.tensor(Z[tr], dtype=torch.float32), torch.tensor(y[tr])
        Xv, yv = torch.tensor(Z[va], dtype=torch.float32), torch.tensor(y[va])
        cnt = np.bincount(y[tr], minlength=K).astype(float)
        wts = torch.tensor(len(tr) / (K * np.maximum(cnt, 1)), dtype=torch.float32)
        self.net = self._make(K)
        opt = torch.optim.Adam(self.net.parameters(), lr=v["lr"])
        best, bad, state, hist = np.inf, 0, None, []
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(v["max_epochs"]):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=g)
            tl, gn = [], []
            for i in range(0, len(perm), v["batch_size"]):
                b = perm[i:i + v["batch_size"]]
                opt.zero_grad()
                loss = self._loss(self.net(Xt[b]), yt[b], wts)
                loss.backward()
                gn.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in self.net.parameters() if p.grad is not None))))
                opt.step()
                tl.append(float(loss.detach()))
            self.net.eval()
            with torch.no_grad():
                vl = float(self._loss(self.net(Xv), yv, wts))
            hist.append(dict(epoch=ep, train_loss=np.mean(tl), val_loss=vl,
                             grad_norm_median=float(np.median(gn)), grad_norm_max=float(np.max(gn))))
            if vl < best - 1e-5:
                best, bad, state = vl, 0, {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= v["patience"]:
                    break
        self.net.load_state_dict(state)
        self.log.update(self.pipe.info(), n_params=n_params(self.net), epochs=len(hist), best_val_loss=best,
                        layers=self.L if self.kind == "vqc" else None, init=self.init, entangle=self.entangle,
                        readout=self.readout, train_seconds=time.perf_counter() - t0, history=hist)
        return self

    def predict(self, F):
        Z = torch.tensor(self.pipe.transform(F), dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            out = self.net(Z).numpy()
        if self.readout == "z0_mse":
            return (out > 0).astype(int), np.stack([-out, out], 1)
        return out.argmax(1), out


# ----------------------------------------------------------------------------- registry
FEATURE_MODELS = {
    # name: (factory, description)
    "SVM-RBF (full)":      (lambda c, s: KernelSVM("rbf", "full", c, s), "RBF-kernel SVM, 10 x C standardised features"),
    "SVM-RBF (6 PCs)":     (lambda c, s: KernelSVM("rbf", "pca6", c, s), "RBF-kernel SVM on the QSVM input"),
    "SVM-cos (full)":      (lambda c, s: KernelSVM("cosine", "full_pi", c, s), "cosine-product kernel, all features in [0, pi]"),
    "SVM-cos (6 PCs)":     (lambda c, s: KernelSVM("cosine", "pca6", c, s), "Eq. (2) evaluated classically: exact classical twin of QSVM"),
    "QSVM":                (lambda c, s: KernelSVM("qsvm", "pca6", c, s), "statevector fidelity kernel, angle embedding + fixed SEL"),
    "QSVM (original circuit)": (lambda c, s: KernelSVM("qsvm_orig", "pca6", c, s),
                                "circuit actually run in the original code: RY, CNOT ladder, RZ(x/2)"),
    "QSVM-ZZ":             (lambda c, s: KernelSVM("zz", "pca6", c, s), "ZZ feature map (data-dependent entanglement)"),
    "QSVM-ZZ (no ZZ)":     (lambda c, s: KernelSVM("zz_noent", "pca6", c, s), "ZZ map without the Z_iZ_j terms (product state)"),
    "RF (full)":           (lambda c, s: SklearnModel("rf", "full", c, s), "200-tree random forest"),
    "RF (6 PCs)":          (lambda c, s: SklearnModel("rf", "pca6", c, s), "random forest on the quantum input"),
    "LogReg (6 PCs)":      (lambda c, s: SklearnModel("logreg", "pca6", c, s), "linear baseline on the quantum input"),
    "VQC":                 (lambda c, s: TorchTabular("vqc", c, s), "variational circuit, K-output softmax read-out"),
    "MLP twin (6 PCs)":    (lambda c, s: TorchTabular("mlp", c, s), "parameter-matched classical twin of the VQC"),
}

CORE_FEATURE_MODELS = ["SVM-RBF (full)", "SVM-cos (6 PCs)", "QSVM", "QSVM (original circuit)", "RF (full)", "VQC",
                       "MLP twin (6 PCs)"]
