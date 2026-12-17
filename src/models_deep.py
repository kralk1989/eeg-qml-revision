"""EEGNet family, all in PyTorch so that the only difference between variants is the head.

Heads (the backbone is identical and shares initialisation for a given seed):
  dense         EEGNet as published: flatten -> Linear(K)                                (E1)
  bneck_linear  flatten -> Linear(6) -> pi*sigmoid -> Linear(K)                          (E2)
  bneck_mlp     ... -> pi*sigmoid -> Linear(6,6) -> tanh -> Linear(K); 42 head params    (E3, matched to SEL's 36)
  bneck_trig    ... -> pi*sigmoid -> [cos z, sin z] -> Linear(K)                         (E4, classical trigonometric head)
  q_noent       ... -> pi*sigmoid -> RY(z) -> 2 x Rot per qubit, no CNOTs -> <Z_i> -> Linear(K)   (E5, product-state quantum head)
  q_sel         ... -> pi*sigmoid -> RY(z) -> 2 StronglyEntanglingLayers -> <Z_i> -> Linear(K)   (E6 = QEEGNet)
The bounded map pi*sigmoid(u) replaces batch-wise min-max scaling, so a test segment's
embedding never depends on the other segments in its batch.
"""
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit

from . import quantum_sim as qs
from .models_features import n_params


class EEGNetBackbone(nn.Module):
    def __init__(self, C, T, F1=8, D=2, F2=16, kern_length=64, dropout=0.25):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_length), padding="same", bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.b2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout), nn.Flatten())
        self.out_dim = F2 * (T // 32)

    def forward(self, x):
        return self.b2(self.b1(x))


class QHead(nn.Module):
    def __init__(self, n, layers, entangle):
        super().__init__()
        self.w = nn.Parameter(torch.rand(layers, n, 3) * 2 * np.pi)
        self.entangle = entangle

    def forward(self, z):
        return qs.t_expval_z(qs.t_sel(qs.t_embed(z), self.w, self.entangle)).float()


class EEGNetVariant(nn.Module):
    def __init__(self, C, T, K, head, cfg):
        super().__init__()
        e = cfg["models"]["eegnet"]
        n = cfg["models"]["n_qubits"]
        self.backbone = EEGNetBackbone(C, T, e["F1"], e["D"], e["F2"], e["kern_length"], e["dropout"])
        d = self.backbone.out_dim
        self.head_name = head
        if head == "dense":
            self.head = nn.Linear(d, K)
            return
        self.bneck = nn.Linear(d, n)
        if head == "bneck_linear":
            self.head = nn.Linear(n, K)
        elif head == "bneck_mlp":
            self.head = nn.Sequential(nn.Linear(n, n), nn.Tanh(), nn.Linear(n, K))
        elif head == "bneck_trig":
            self.head = nn.Linear(2 * n, K)
        elif head in ("q_noent", "q_sel"):
            self.q = QHead(n, cfg["models"]["q_head_layers"], entangle=(head == "q_sel"))
            self.head = nn.Linear(n, K)
        else:
            raise ValueError(head)

    def forward(self, x):
        h = self.backbone(x)
        if self.head_name == "dense":
            return self.head(h)
        z = np.pi * torch.sigmoid(self.bneck(h))
        if self.head_name == "bneck_trig":
            z = torch.cat([torch.cos(z), torch.sin(z)], 1)
        elif self.head_name in ("q_noent", "q_sel"):
            z = self.q(z)
        return self.head(z)

    def param_report(self):
        rep = {"backbone": n_params(self.backbone), "total": n_params(self)}
        if self.head_name != "dense":
            rep["bottleneck"] = n_params(self.bneck)
        if hasattr(self, "q"):
            rep["quantum_head"] = n_params(self.q)
        rep["output_layer"] = n_params(self.head)
        return rep


HEAD_LABEL = {"dense": "EEGNet", "bneck_linear": "EEGNet+bneck (linear)", "bneck_mlp": "EEGNet+bneck (MLP, matched)",
              "bneck_trig": "EEGNet+bneck (trig)", "q_noent": "QEEGNet (no entanglement)", "q_sel": "QEEGNet"}


class DeepModel:
    def __init__(self, head, cfg, seed, device=None):
        self.head, self.cfg, self.seed = head, cfg, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.log = {}

    def fit(self, X, y, groups):
        t0 = time.perf_counter()
        e = self.cfg["models"]["eegnet"]
        torch.manual_seed(self.seed)          # same backbone initialisation for every head
        np.random.seed(self.seed)
        K = len(np.unique(y))
        tr, va = next(GroupShuffleSplit(1, test_size=self.cfg["cv"]["val_fraction"], random_state=self.seed)
                      .split(X, y, groups))
        N, C, T = X.shape
        self.net = EEGNetVariant(C, T, K, self.head, self.cfg).to(self.device)
        cnt = np.bincount(y[tr], minlength=K).astype(float)
        wts = torch.tensor(len(tr) / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=self.device)
        lossf = nn.CrossEntropyLoss(weight=wts)
        opt = torch.optim.Adam(self.net.parameters(), lr=e["lr"])
        Xv = torch.tensor(X[va][:, None], device=self.device)
        yv = torch.tensor(y[va], device=self.device)
        best, bad, state, hist = np.inf, 0, None, []
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(e["max_epochs"]):
            self.net.train()
            perm = torch.randperm(len(tr), generator=g).numpy()
            tl = []
            for i in range(0, len(perm), e["batch_size"]):
                b = tr[perm[i:i + e["batch_size"]]]
                xb = torch.tensor(X[b][:, None], device=self.device)
                yb = torch.tensor(y[b], device=self.device)
                opt.zero_grad()
                loss = lossf(self.net(xb), yb)
                loss.backward()
                opt.step()
                tl.append(float(loss))
            self.net.eval()
            with torch.no_grad():
                logits = torch.cat([self.net(Xv[i:i + 256]) for i in range(0, len(yv), 256)])
                vl = float(lossf(logits, yv))
            hist.append(dict(epoch=ep, train_loss=float(np.mean(tl)), val_loss=vl))
            if vl < best - 1e-5:
                best, bad = vl, 0
                state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= e["patience"]:
                    break
        self.net.load_state_dict(state)
        self.log.update(params=self.net.param_report(), epochs=len(hist), best_val_loss=best,
                        train_seconds=time.perf_counter() - t0, device=self.device, history=hist)
        return self

    def predict(self, X):
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                out.append(self.net(torch.tensor(X[i:i + 256][:, None], device=self.device)).cpu().numpy())
        out = np.concatenate(out)
        return out.argmax(1), out
