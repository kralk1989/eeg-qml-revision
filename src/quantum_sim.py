"""Exact statevector simulation of the circuits used in the paper.

Two implementations of the same gates:
  * numpy  (complex128) - fidelity kernels (QSVM, ZZ map), noise/shot studies
  * torch  (complex64)  - differentiable circuits (VQC, QEEGNet heads); gradients by
                          backpropagation through the exact statevector, which equals the
                          parameter-shift gradient for these gates (checked in tests/).
Wire 0 is the most significant tensor factor, as in PennyLane; tests/test_simulator.py
checks every circuit against PennyLane's default.qubit.

StronglyEntanglingLayers follows PennyLane exactly: layer l applies Rot(phi, theta, omega)
= RZ(omega) RY(theta) RZ(phi) on every wire, then CNOT(i, (i + r_l) mod n) for i = 0..n-1
with r_l = (l mod (n-1)) + 1.
"""
import numpy as np
import torch


# ============================================================================ numpy
def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)


def _rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c + 0j, -1j * s], -1), np.stack([-1j * s, c + 0j], -1)], -2)


def _rz(t):
    t = np.asarray(t, float)
    z = np.zeros(t.shape)
    return np.stack([np.stack([np.exp(-0.5j * t), z + 0j], -1), np.stack([z + 0j, np.exp(0.5j * t)], -1)], -2)


def _rot(phi, theta, omega):
    return _rz(omega) @ _ry(theta) @ _rz(phi)


def apply_1q(psi, U, w):
    """psi: (B, 2, ..., 2); U: (2,2) or (B,2,2)."""
    psi = np.moveaxis(psi, w + 1, 1)
    sh = psi.shape
    out = (U @ psi.reshape(sh[0], 2, -1)).reshape(sh)
    return np.moveaxis(out, 1, w + 1)


def apply_cnot(psi, c, t):
    psi = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[c + 1] = 1
    sub = psi[tuple(idx)]
    ta = t if t > c else t + 1
    psi[tuple(idx)] = np.flip(sub, axis=ta)
    return psi


def zero_state(B, n):
    psi = np.zeros((B,) + (2,) * n, complex)
    psi[(slice(None),) + (0,) * n] = 1.0
    return psi


def angle_embed(X, axis="Y"):
    B, n = X.shape
    psi = zero_state(B, n)
    g = {"X": _rx, "Y": _ry}[axis]
    for i in range(n):
        psi = apply_1q(psi, g(X[:, i]), i)
    return psi


def sel_np(psi, weights):
    L, n, _ = weights.shape
    for l in range(L):
        for i in range(n):
            psi = apply_1q(psi, _rot(*weights[l, i]), i)
        if n > 1:
            r = (l % (n - 1)) + 1
            for i in range(n):
                psi = apply_cnot(psi, i, (i + r) % n)
    return psi


def fixed_sel_weights(n_layers, n_qubits, seed):
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, (n_layers, n_qubits, 3))


def qsvm_states(X, weights, axis="Y"):
    """|psi(x)> = W S(x)|0>  as (B, 2^n) complex vectors."""
    psi = sel_np(angle_embed(X, axis), weights)
    return psi.reshape(len(X), -1)


def ladder_rz_states(X, reps=1):
    """The QSVM feature map of the ORIGINAL submission's code: RY(x_i) on every qubit, then `reps` times
    [CNOT(i, i+1) for i = 0..n-2, then RZ(x_i / 2) on every qubit]. The data-dependent RZ gates act
    after the entangling CNOTs, so Eq. (2) does not apply to this map."""
    B, n = X.shape
    psi = angle_embed(X, "Y")
    for _ in range(reps):
        for i in range(n - 1):
            psi = apply_cnot(psi, i, i + 1)
        for i in range(n):
            psi = apply_1q(psi, _rz(0.5 * X[:, i]), i)
    return psi.reshape(B, -1)


def _hadamard_n(n):
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    M = np.array([[1.0]])
    for _ in range(n):
        M = np.kron(M, H)
    return M


def zz_states(X, reps=2, entangle=True):
    """Havlicek et al. ZZ feature map: (U_Z(x) H^n)^reps |0>, with
    U_Z(x) = exp(i [sum_i x_i Z_i + sum_{i<j} (pi - x_i)(pi - x_j) Z_i Z_j]).
    entangle=False drops the Z_i Z_j terms (product-state control)."""
    B, n = X.shape
    bits = ((np.arange(2 ** n)[:, None] >> np.arange(n)[::-1]) & 1)   # wire 0 = MSB
    z = 1 - 2 * bits                                                   # (2^n, n), +1 for |0>
    phase = X @ z.T                                                    # sum_i x_i z_i
    if entangle:
        for i in range(n):
            for j in range(i + 1, n):
                phase = phase + np.outer((np.pi - X[:, i]) * (np.pi - X[:, j]), z[:, i] * z[:, j])
    D = np.exp(1j * phase)                                             # (B, 2^n)
    H = _hadamard_n(n)
    psi = np.zeros((B, 2 ** n), complex)
    psi[:, 0] = 1
    for _ in range(reps):
        psi = psi @ H.T
        psi = psi * D
    return psi


def fidelity_kernel(Pa, Pb):
    return np.abs(Pa.conj() @ Pb.T) ** 2


def cosine_product_kernel(Xa, Xb):
    """Eq. (2): prod_i cos^2((x_i - x'_i)/2), evaluated classically in O(d)."""
    return np.prod(np.cos((Xa[:, None, :] - Xb[None, :, :]) / 2) ** 2, axis=-1)


def cosine_feature_map(X):
    """Explicit 2^d real feature map phi(x) = (x)_i (cos(x_i/2), sin(x_i/2)); k = (phi.phi')^2."""
    out = np.ones((len(X), 1))
    for i in range(X.shape[1]):
        f = np.stack([np.cos(X[:, i] / 2), np.sin(X[:, i] / 2)], 1)
        out = (out[:, :, None] * f[:, None, :]).reshape(len(X), -1)
    return out


def noisy_kernel(K, shots=None, p_depol=0.0, n_qubits=6, rng=None, symmetric=False):
    """Finite-shot and global-depolarising model of the compute-uncompute kernel estimate:
    k' = (1-p) k + p / 2^n, then k_hat = Binomial(shots, k') / shots."""
    rng = rng or np.random.default_rng(0)
    Kp = (1 - p_depol) * K + p_depol / 2 ** n_qubits
    if shots:
        Kp = rng.binomial(shots, np.clip(Kp, 0, 1)) / shots
    if symmetric:
        Kp = np.triu(Kp, 1)
        Kp = Kp + Kp.T + np.eye(len(Kp)) * ((1 - p_depol) + p_depol / 2 ** n_qubits)
    return Kp


def psd_project(K):
    w, V = np.linalg.eigh((K + K.T) / 2)
    return (V * np.clip(w, 0, None)) @ V.T


# ============================================================================ torch
def _t_ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64)


def _t_rz(t):
    e = torch.exp(-0.5j * t.to(torch.complex64))
    z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)


def _t_rot(phi, theta, omega):
    return _t_rz(omega) @ _t_ry(theta) @ _t_rz(phi)


def t_apply_1q(psi, U, w):
    psi = psi.movedim(w + 1, 1)
    sh = psi.shape
    out = (U @ psi.reshape(sh[0], 2, -1)).reshape(sh)
    return out.movedim(1, w + 1)


def t_apply_cnot(psi, c, t):
    ta = t if t > c else t + 1
    p0 = psi.select(c + 1, 0)
    p1 = psi.select(c + 1, 1).flip(ta)
    return torch.stack([p0, p1], dim=c + 1)


def t_embed(x):
    B, n = x.shape
    psi = torch.zeros((B,) + (2,) * n, dtype=torch.complex64, device=x.device)
    psi[(slice(None),) + (0,) * n] = 1.0
    for i in range(n):
        psi = t_apply_1q(psi, _t_ry(x[:, i]), i)
    return psi


def t_sel(psi, weights, entangle=True):
    L, n, _ = weights.shape
    for l in range(L):
        for i in range(n):
            psi = t_apply_1q(psi, _t_rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2]), i)
        if entangle and n > 1:
            r = (l % (n - 1)) + 1
            for i in range(n):
                psi = t_apply_cnot(psi, i, (i + r) % n)
    return psi


def t_vqc_layers(psi, weights, entangle=True):
    """Original VQC ansatz: per layer RY(theta_i) RZ(phi_i) on every wire, then a CNOT ring i -> i+1."""
    L, n, _ = weights.shape
    for l in range(L):
        for i in range(n):
            psi = t_apply_1q(psi, _t_rz(weights[l, i, 1]) @ _t_ry(weights[l, i, 0]), i)
        if entangle and n > 1:
            for i in range(n):
                psi = t_apply_cnot(psi, i, (i + 1) % n)
    return psi


def t_expval_z(psi):
    B = psi.shape[0]
    n = psi.ndim - 1
    prob = (psi.abs() ** 2).reshape(B, -1)
    bits = ((torch.arange(2 ** n, device=psi.device)[:, None] >> torch.arange(n - 1, -1, -1, device=psi.device)) & 1)
    z = (1 - 2 * bits).to(prob.dtype)
    return prob @ z                                                     # (B, n)
