"""Checks the in-house statevector simulator against PennyLane default.qubit and verifies
Eq. (2) of the paper. Run:  python -m tests.test_simulator   (writes results/kernel_equivalence_check.json)"""
import json
import os
import time

import numpy as np
import torch

from src import quantum_sim as qs


def check_against_pennylane(n=6, n_pairs=400, seed=0):
    import pennylane as qml
    rng = np.random.default_rng(seed)
    dev = qml.device("default.qubit", wires=n)
    out = {}

    for axis in ["X", "Y"]:
        W = rng.uniform(0, 2 * np.pi, (2, n, 3))

        @qml.qnode(dev)
        def state(x):
            qml.AngleEmbedding(x, wires=range(n), rotation=axis)
            qml.StronglyEntanglingLayers(W, wires=range(n))
            return qml.state()

        @qml.qnode(dev)
        def kernel_circuit(x1, x2):            # compute-uncompute circuit, P(|0...0>)
            qml.AngleEmbedding(x1, wires=range(n), rotation=axis)
            qml.StronglyEntanglingLayers(W, wires=range(n))
            qml.adjoint(qml.StronglyEntanglingLayers)(W, wires=range(n))
            qml.adjoint(qml.AngleEmbedding)(x2, wires=range(n), rotation=axis)
            return qml.probs(wires=range(n))

        X1 = rng.uniform(0, np.pi, (n_pairs, n))
        X2 = rng.uniform(0, np.pi, (n_pairs, n))
        ours = qs.qsvm_states(X1[:20], W, axis)
        pl = np.stack([np.asarray(state(x)) for x in X1[:20]])
        out[f"state_maxdiff_{axis}"] = float(np.abs(ours - pl).max())
        k_pl = np.array([float(kernel_circuit(a, b)[0]) for a, b in zip(X1, X2)])
        k_cos = np.prod(np.cos((X1 - X2) / 2) ** 2, axis=1)
        P1, P2 = qs.qsvm_states(X1, W, axis), qs.qsvm_states(X2, W, axis)
        k_ours = np.abs(np.sum(P1.conj() * P2, axis=1)) ** 2
        out[f"kernel_pennylane_vs_eq2_maxdiff_{axis}"] = float(np.abs(k_pl - k_cos).max())
        out[f"kernel_simulator_vs_eq2_maxdiff_{axis}"] = float(np.abs(k_ours - k_cos).max())

    # ZZ feature map vs PennyLane (explicit gates)
    X = rng.uniform(0, np.pi, (5, n))

    @qml.qnode(dev)
    def zz(x):
        for _ in range(2):
            for i in range(n):
                qml.Hadamard(i)
            # exp(i x_i Z_i) = RZ(-2 x_i);  exp(i a Z_i Z_j) = IsingZZ(-2 a)
            for i in range(n):
                qml.RZ(-2 * x[i], wires=i)
            for i in range(n):
                for j in range(i + 1, n):
                    qml.IsingZZ(-2 * (np.pi - x[i]) * (np.pi - x[j]), wires=[i, j])
        return qml.state()

    @qml.qnode(dev)
    def orig(x):                                   # original submission's QSVM feature map
        for i in range(n):
            qml.RY(x[i], wires=i)
        for i in range(n - 1):
            qml.CNOT(wires=[i, i + 1])
        for i in range(n):
            qml.RZ(x[i] * 0.5, wires=i)
        return qml.state()

    o1 = qs.ladder_rz_states(X)
    o2 = np.stack([np.asarray(orig(x)) for x in X])
    out["original_qsvm_state_maxdiff"] = float(np.abs(o1 - o2).max())
    Xa, Xb = rng.uniform(0, np.pi, (200, n)), rng.uniform(0, np.pi, (200, n))
    ko = np.abs(np.sum(qs.ladder_rz_states(Xa).conj() * qs.ladder_rz_states(Xb), 1)) ** 2
    out["original_qsvm_kernel_vs_eq2_maxdiff (expected > 0)"] = float(np.abs(ko - np.prod(np.cos((Xa - Xb) / 2) ** 2, 1)).max())

    ours = qs.zz_states(X)
    pl = np.stack([np.asarray(zz(x)) for x in X])
    ph = np.exp(-1j * np.angle(np.sum(pl.conj() * ours, 1)))[:, None]   # global phase
    out["zz_state_maxdiff"] = float(np.abs(ours * ph - pl).max())

    # torch SEL head and VQC ansatz vs PennyLane
    Wt = rng.uniform(0, 2 * np.pi, (2, n, 3))
    x = rng.uniform(0, np.pi, (4, n))

    @qml.qnode(dev)
    def head(z):
        qml.AngleEmbedding(z, wires=range(n), rotation="Y")
        qml.StronglyEntanglingLayers(Wt, wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    @qml.qnode(dev)
    def vqc(z):
        qml.AngleEmbedding(z, wires=range(n), rotation="Y")
        for l in range(2):
            for i in range(n):
                qml.RY(Wt[l, i, 0], wires=i)
                qml.RZ(Wt[l, i, 1], wires=i)
            for i in range(n):
                qml.CNOT(wires=[i, (i + 1) % n])
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    xt = torch.tensor(x, dtype=torch.float32)
    wt = torch.tensor(Wt, dtype=torch.float32)
    e1 = qs.t_expval_z(qs.t_sel(qs.t_embed(xt), wt)).numpy()
    e2 = qs.t_expval_z(qs.t_vqc_layers(qs.t_embed(xt), wt)).numpy()
    out["sel_head_maxdiff"] = float(np.abs(e1 - np.array([head(z) for z in x])).max())
    out["vqc_ansatz_maxdiff"] = float(np.abs(e2 - np.array([vqc(z) for z in x])).max())

    # gradient: backprop through statevector == parameter-shift
    @qml.qnode(dev, diff_method="parameter-shift", interface="torch")
    def head_t(z, w):
        qml.AngleEmbedding(z, wires=range(n), rotation="Y")
        qml.StronglyEntanglingLayers(w, wires=range(n))
        return qml.expval(qml.PauliZ(0))

    w1 = torch.tensor(Wt, dtype=torch.float64, requires_grad=True)
    head_t(torch.tensor(x[0]), w1).backward()
    w2 = torch.tensor(Wt, dtype=torch.float32, requires_grad=True)
    qs.t_expval_z(qs.t_sel(qs.t_embed(xt[:1]), w2))[0, 0].backward()
    out["grad_backprop_vs_parameter_shift_maxdiff"] = float((w1.grad.float() - w2.grad).abs().max())
    return out


def check_explicit_feature_map(n=6, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, np.pi, (200, n))
    phi = qs.cosine_feature_map(X)
    K1 = (phi @ phi.T) ** 2
    K2 = qs.cosine_product_kernel(X, X)
    return {"explicit_64dim_map_vs_eq2_maxdiff": float(np.abs(K1 - K2).max()), "phi_dim": phi.shape[1]}


if __name__ == "__main__":
    t = time.time()
    res = {**check_against_pennylane(), **check_explicit_feature_map()}
    res["seconds"] = round(time.time() - t, 1)
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/kernel_equivalence_check.json", "w"), indent=2)
    for k, v in res.items():
        print(f"{k:45s} {v}")
    tol = {k: v for k, v in res.items() if "maxdiff" in k}
    bad = {k: v for k, v in tol.items() if "expected" not in k and
           v > (1e-5 if ("head" in k or "vqc" in k or "grad" in k) else 1e-10)}
    assert not bad, f"FAILED: {bad}"
    print("ALL CHECKS PASSED")
