#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh


def build_fermion_ops():
    """Basis: |00>, |10>, |01>, |11>."""
    d1 = np.zeros((4, 4), dtype=complex)
    d2 = np.zeros((4, 4), dtype=complex)

    # d1
    d1[0, 1] = 1.0   # |10> -> |00>
    d1[2, 3] = 1.0   # |11> -> |01>

    # d2 (Jordan-Wigner sign from n1)
    d2[0, 2] = 1.0   # |01> -> |00>
    d2[1, 3] = -1.0  # |11> -> -|10>

    d1d = d1.conj().T
    d2d = d2.conj().T
    n1 = d1d @ d1
    n2 = d2d @ d2
    ntot = n1 + n2
    return d1, d2, d1d, d2d, n1, n2, ntot


def hs_many_body_h_components(e1, e2, A, d1, d2):
    d1d = d1.conj().T
    d2d = d2.conj().T
    n1 = d1d @ d1
    n2 = d2d @ d2
    hop = d1d @ d2 + d2d @ d1

    H0 = e1 * n1 + e2 * n2
    H1 = 0.5 * A * hop   # Fourier +1
    Hm1 = 0.5 * A * hop  # Fourier -1
    return H0, H1, Hm1


def build_floquet_hamiltonian(H0, H1, Hm1, omega, N):
    d = H0.shape[0]
    NF = 2 * N + 1
    dim = d * NF
    HF = np.zeros((dim, dim), dtype=complex)
    ns = np.arange(-N, N + 1)

    for a, n in enumerate(ns):
        for b, m in enumerate(ns):
            block = np.zeros((d, d), dtype=complex)
            diff = n - m
            if diff == 0:
                block = H0 - n * omega * np.eye(d)
            elif diff == 1:
                block = H1
            elif diff == -1:
                block = Hm1
            i0, i1 = a * d, (a + 1) * d
            j0, j1 = b * d, (b + 1) * d
            HF[i0:i1, j0:j1] = block
    return HF


def fermi(E, mu, kT):
    x = (E - mu) / kT
    x = np.clip(x, -700, 700)
    return 1.0 / (np.exp(x) + 1.0)


def build_Ak_tensors(Y, Evals, Doj, omega, N, mu, kT):
    """
    Build Fourier tensors A_k, Ad_k for
      d_jl(t) = sum_k A_k exp(i k omega t)
      \tilde d^\dagger_jl(t) = sum_k Ad_k exp(i k omega t)
    """
    Omega = Evals[:, None] - Evals[None, :]
    Fp = fermi(Omega, mu, kT)
    Fm = fermi(-Omega, mu, kT)

    K = Y @ (Fp * Doj) @ Y.conj().T
    Kt_dag = Y @ (Fm * Doj.conj().T) @ Y.conj().T

    d = 4
    NF = 2 * N + 1
    blocks_K = K.reshape(NF, d, NF, d).transpose(0, 2, 1, 3)      # n,m,a,b
    blocks_Kt = Kt_dag.reshape(NF, d, NF, d).transpose(0, 2, 1, 3) # n,m,a,b

    ks = np.arange(-2 * N, 2 * N + 1)
    Ak = np.zeros((len(ks), d, d), dtype=complex)
    Adk = np.zeros((len(ks), d, d), dtype=complex)

    ns = np.arange(-N, N + 1)
    for idx, k in enumerate(ks):
        mask = (ns[:, None] - ns[None, :]) == k
        Ak[idx] = np.einsum('nm,nmab->ab', mask.astype(float), blocks_K)
        Adk[idx] = np.einsum('nm,nmab->ab', mask.astype(float), blocks_Kt)

    return ks, Ak, Adk


def reconstruct_from_fourier(t, ks, Ak, omega):
    phase = np.exp(1j * ks * omega * t)
    return np.einsum('k,kab->ab', phase, Ak)


def make_rhs(params, precomp):
    omega = params['omega']
    e1, e2, A = params['e1'], params['e2'], params['A']
    d_ops = precomp['d_ops']
    dd_ops = [d.conj().T for d in d_ops]
    n1, n2 = precomp['n1'], precomp['n2']

    # lead/channel couplings, serial geometry
    # rows: lead L,R ; cols: channel 1,2
    g = precomp['gammas']

    ks = precomp['ks']
    Ak = precomp['Ak']      # shape (2 leads, 2 ch, nk, 4,4)
    Adk = precomp['Adk']

    hop = dd_ops[0] @ d_ops[1] + dd_ops[1] @ d_ops[0]

    def Hs_t(t):
        return e1 * n1 + e2 * n2 + A * np.cos(omega * t) * hop

    def rhs(t, rho):
        Ht = Hs_t(t)
        comm = -1j * (Ht @ rho - rho @ Ht)
        diss = np.zeros_like(rho)

        # pre-evaluate all d_jl(t), tilde_d^dagger_jl(t)
        djl = [[None, None], [None, None]]
        td_dag = [[None, None], [None, None]]
        td = [[None, None], [None, None]]
        for l in range(2):
            for j in range(2):
                djl[l][j] = reconstruct_from_fourier(t, ks, Ak[l, j], omega)
                td_dag[l][j] = reconstruct_from_fourier(t, ks, Adk[l, j], omega)
                td[l][j] = td_dag[l][j].conj().T

        # HS-FQME-like dissipator in matrix form (WBL, no principal value)
        for l in range(2):
            for i in range(2):
                for j in range(2):
                    gij = g[l, i, j]
                    if abs(gij) < 1e-18:
                        continue
                    di = d_ops[i]
                    djd = dd_ops[j]
                    term = (
                        di @ rho @ td_dag[l][j]
                        + td[l][i] @ rho @ djd
                        - djd @ di @ rho
                        - rho @ djd @ di
                    )
                    diss += gij * term

        return comm + diss

    return rhs


def symmetrize_normalize_rho(rho):
    rho = 0.5 * (rho + rho.conj().T)
    tr = np.trace(rho)
    if abs(tr) > 1e-15:
        rho = rho / tr
    return rho


def rk4_evolve(rhs, rho0, t_grid):
    rhos = np.zeros((len(t_grid),) + rho0.shape, dtype=complex)
    rhos[0] = symmetrize_normalize_rho(rho0)
    for k in range(len(t_grid) - 1):
        t = t_grid[k]
        dt = t_grid[k + 1] - t
        r = rhos[k]

        k1 = rhs(t, r)
        k2 = rhs(t + 0.5 * dt, r + 0.5 * dt * k1)
        k3 = rhs(t + 0.5 * dt, r + 0.5 * dt * k2)
        k4 = rhs(t + dt, r + dt * k3)

        rn = r + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        rhos[k + 1] = symmetrize_normalize_rho(rn)
    return rhos


def main():
    # Parameters (Fig.2/4 style)
    e1 = -0.1
    e2 = 0.1
    A = 0.1
    omega = 0.2
    N = 3
    kT = 0.0036
    GammaL = 0.0025
    GammaR = 0.0025
    muR = -0.4
    muL_list = [-0.1, 0.0, 0.1, 0.2]

    t0, tmax, dt = 0.0, 600.0, 0.02
    t_grid = np.arange(t0, tmax + 0.5 * dt, dt)
    T = 2 * np.pi / omega

    d1, d2, d1d, d2d, n1, n2, ntot = build_fermion_ops()
    H0, H1, Hm1 = hs_many_body_h_components(e1, e2, A, d1, d2)
    HF = build_floquet_hamiltonian(H0, H1, Hm1, omega, N)

    herm_norm = np.linalg.norm(HF - HF.conj().T)
    print(f"||H_F - H_F^†|| = {herm_norm:.3e}")

    Evals, Y = eigh(HF)

    d = 4
    NF = 2 * N + 1
    P0 = np.zeros((NF, NF), dtype=complex)
    P0[N, N] = 1.0
    Dproj1 = np.kron(P0, d1)
    Dproj2 = np.kron(P0, d2)
    Do1 = Y.conj().T @ Dproj1 @ Y
    Do2 = Y.conj().T @ Dproj2 @ Y

    params = dict(omega=omega, e1=e1, e2=e2, A=A)

    plt.figure(figsize=(8.2, 5.2))

    for muL in muL_list:
        # Γ matrices in channel space
        # serial coupling: L->level1, R->level2
        GammaL_mat = np.array([[GammaL, 0.0], [0.0, 0.0]], dtype=float)
        GammaR_mat = np.array([[0.0, 0.0], [0.0, GammaR]], dtype=float)
        gammas = np.stack([GammaL_mat, GammaR_mat], axis=0)

        ks, AkL1, AdkL1 = build_Ak_tensors(Y, Evals, Do1, omega, N, muL, kT)
        _, AkL2, AdkL2 = build_Ak_tensors(Y, Evals, Do2, omega, N, muL, kT)
        _, AkR1, AdkR1 = build_Ak_tensors(Y, Evals, Do1, omega, N, muR, kT)
        _, AkR2, AdkR2 = build_Ak_tensors(Y, Evals, Do2, omega, N, muR, kT)

        Ak = np.array([
            [AkL1, AkL2],
            [AkR1, AkR2],
        ], dtype=complex)
        Adk = np.array([
            [AdkL1, AdkL2],
            [AdkR1, AdkR2],
        ], dtype=complex)

        # Hermitian-conjugate relation checks (random t)
        rng = np.random.default_rng(2024)
        ts = rng.uniform(t0, tmax, size=3)
        print(f"\nμL = {muL:.3f} conjugation checks:")
        for tt in ts:
            dL1 = reconstruct_from_fourier(tt, ks, Ak[0, 0], omega)
            dL1_dag_from_coeff = reconstruct_from_fourier(tt, ks, np.conj(Ak[0, 0][:, :, :].transpose(0, 2, 1)), -omega)
            err1 = np.linalg.norm(dL1.conj().T - dL1_dag_from_coeff)

            tdL1_dag = reconstruct_from_fourier(tt, ks, Adk[0, 0], omega)
            tdL1 = tdL1_dag.conj().T
            err2 = np.linalg.norm(tdL1_dag.conj().T - tdL1)
            print(f"  t={tt:.3f}: ||d^†-rebuild||={err1:.3e}, ||(tilde d^†)^†-tilde d||={err2:.3e}")

        precomp = dict(
            d_ops=[d1, d2],
            n1=n1,
            n2=n2,
            gammas=gammas,
            ks=ks,
            Ak=Ak,
            Adk=Adk,
        )

        rhs = make_rhs(params, precomp)

        rho0 = np.zeros((4, 4), dtype=complex)
        rho0[0, 0] = 1.0  # |00><00|

        rhos = rk4_evolve(rhs, rho0, t_grid)
        n_t = np.einsum('tij,ji->t', rhos, ntot).real

        mask = t_grid >= (tmax - T)
        plateau = n_t[mask].mean()
        print(f"μL = {muL:.3f}, plateau = {plateau:.8f}")

        plt.plot(t_grid, n_t, lw=1.6, label=fr'$\mu_L={muL:.1f}$')
        plt.hlines(plateau, tmax - T, tmax, colors='k', linestyles='--', lw=1.0)

    plt.xlabel('t')
    plt.ylabel(r'$\langle n \rangle$')
    plt.title('HS-FQME reproduction of Fig.4(a)-style dynamics')
    plt.xlim(t0, tmax)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig('fig4a_repro.png', dpi=180)
    print("\nSaved figure: fig4a_repro.png")


if __name__ == '__main__':
    main()
