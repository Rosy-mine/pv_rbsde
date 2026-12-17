# -*- coding: utf-8 -*-
"""
pv_rbsde -- PV physics + LSMC solver of the reflected BSDE (RBSDE).

PV physics (Section 2.3 of the paper, Eqs. 5-7)
-----------------------------------------------
  T_cell = T_amb + (G/800) (NOCT-20) / (1 + beta v)
  P_PV   = P_STC * n_modules * [1 - gamma_temp (T_cell - 25)] * (G/G_STC)
  P_AC   = eta_inv(p) * P_PV,   p = P_PV / P_inv_nom
  eta_inv(p): Schmidt three-point efficiency parabola through
              (0.1, eta10), (0.5, eta50), (1.0, eta100)
  P_max  = (P_STC * n_modules) / ISR     # inverter capacity limit

RBSDE (Section 2.4, Eq. 9)
--------------------------
  Y_t = xi + int_t^T [P_AC(X_s) - (gamma/2)|Z_s|^2] ds
        - int_t^T Z_s dW_s - (K_T - K_t)
  Y_t <= Phi(X_t) = P_max (T - t)
  int_0^T (Y_s - Phi(X_s)) dK_s = 0,  K increasing, K_0 = 0

Y = expected remaining deliverable (AC) energy; K = reflected term
(quantifies stochastic clipped energy); Z = sensitivity (uncertainty
decomposition).

LSMC scheme (Gobet-Lemor-Warin style, with obstacle projection):
  V_N = 0
  for n = N-1 .. 0:
     Z_{n+1} : regression of Y_{n+1} dW_n on basis B(X_n)      (per noise)
     f_{n+1} = P_AC_{n+1} - (gamma/2) |Z_{n+1}|^2
     V_n     = regression of V_{n+1} + f_{n+1} dt on B(X_n)
     Y_n     = min(V_n, Phi_n);  K_n = (V_n - Phi_n)+
  Y_0 = Y at n = 0;  per-path clipped energy:
     K_path = sum_n dt * max(P_AC_n - P_max, 0)
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------
# PV physics
# ----------------------------------------------------------------------
def schmidt_eta_params(eta10: float, eta50: float, eta100: float):
    """Quadratic eta(p) = a + b p + c p^2 through the three datasheet points."""
    x = np.array([0.1, 0.5, 1.0])
    y = np.array([eta10, eta50, eta100])
    A = np.vstack([np.ones(3), x, x ** 2]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


class PVPhysics:
    def __init__(self, system: dict):
        self.P_STC = system["P_STC"]
        self.n_modules = system["n_modules"]
        self.G_STC = system["G_STC"]
        self.NOCT = system["NOCT"]
        self.beta = system["beta_wind"]
        self.gamma = system["gamma_temp"]
        self.P_inv_nom = system["P_inv_nom"]
        inv = system["inverter_eta"]
        if inv["model"] == "schmidt":
            self.eta_coef = schmidt_eta_params(inv["eta_10"], inv["eta_50"], inv["eta_100"])
        else:
            self.eta_coef = None
            self.eta_const = inv.get("eta_const", 0.96)
        self.P_PV_nom = self.P_STC * self.n_modules          # kW

    def p_max(self, ISR: float) -> float:
        return self.P_PV_nom / ISR                          # kW

    def ac_power(self, G: np.ndarray, T_amb: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Return P_AC (kW) arrays for state arrays G, T_amb, v (any shape)."""
        T_cell = T_amb + (G / 800.0) * (self.NOCT - 20.0) / (1.0 + self.beta * v)
        P_PV = self.P_STC * self.n_modules * (1.0 - self.gamma * (T_cell - 25.0)) \
               * (G / self.G_STC)
        P_PV = np.maximum(P_PV, 0.0)
        p = P_PV / self.P_inv_nom
        if self.eta_coef is not None:
            a, b, c = self.eta_coef
            eta = np.clip(a + b * p + c * p ** 2, 0.0, 1.0)
        else:
            eta = np.full_like(p, self.eta_const)
        return eta * P_PV

    def deliverable_energy(self, G, T_amb, v, dt_days: float, ISR: float) -> np.ndarray:
        """Pathwise delivered energy with instantaneous clipping:
        E = sum_n dt * min(P_AC_n, P_max).  (kWh per path)"""
        P_AC = self.ac_power(G, T_amb, v)
        P_max = self.p_max(ISR)
        return np.sum(np.minimum(P_AC, P_max) * dt_days, axis=1)

    def clipped_energy(self, G, T_amb, v, dt_days: float, ISR: float) -> np.ndarray:
        """Pathwise clipped energy: sum_n dt * max(P_AC_n - P_max, 0)."""
        P_AC = self.ac_power(G, T_amb, v)
        P_max = self.p_max(ISR)
        return np.sum(np.maximum(P_AC - P_max, 0.0) * dt_days, axis=1)


# ----------------------------------------------------------------------
# LSMC basis functions
# ----------------------------------------------------------------------
def build_basis(X: np.ndarray, degree: int = 2) -> np.ndarray:
    """Polynomial basis of the state X = (k, T, v): degree 1..`degree`
    including cross terms. Returns (n_samples, n_basis)."""
    k = X[:, 0]
    T = X[:, 1]
    v = X[:, 2]
    cols = [np.ones_like(k), k, T, v]
    if degree >= 2:
        cols += [k ** 2, T ** 2, v ** 2, k * T, k * v, T * v]
    if degree >= 3:
        cols += [k ** 3, T ** 3, v ** 3, k ** 2 * T, k ** 2 * v,
                 T ** 2 * k, T ** 2 * v, v ** 2 * k, v ** 2 * T, k * T * v]
    return np.column_stack(cols)


def build_basis_grad(X: np.ndarray, degree: int = 2):
    """Analytic gradients of the basis w.r.t. (k, T, v).
    Returns (d/dk, d/dT, d/dv), each an (n_samples, n_basis) array."""
    k = X[:, 0]
    T = X[:, 1]
    v = X[:, 2]
    z = np.zeros_like(k)
    o = np.ones_like(k)
    gk = [z, o, z, z]
    gt = [z, z, o, z]
    gv = [z, z, z, o]
    if degree >= 2:
        gk += [2 * k, z, z, T, v, z]
        gt += [z, 2 * T, z, k, z, v]
        gv += [z, z, 2 * v, z, k, T]
    if degree >= 3:
        gk += [3 * k ** 2, z, z, 2 * k * T, 2 * k * v, T ** 2, z, v ** 2, z, T * v]
        gt += [z, 3 * T ** 2, z, k ** 2, z, 2 * T * k, 2 * T * v, z, v ** 2, k * v]
        gv += [z, z, 3 * v ** 2, z, k ** 2, z, T ** 2, 2 * v * k, 2 * v * T, k * T]
    return np.column_stack(gk), np.column_stack(gt), np.column_stack(gv)


def _ols(target: np.ndarray, B: np.ndarray, ridge: float = 1e-9):
    """Ridge regression coefficients. The tiny ridge keeps the solve stable
    when the basis is (nearly) rank deficient (e.g. all paths share the
    same initial state at n = 0)."""
    A = B.T @ B + ridge * np.eye(B.shape[1])
    return np.linalg.solve(A, B.T @ target)


# ----------------------------------------------------------------------
# RBSDE solver
# ----------------------------------------------------------------------
class RBSDESSolver:
    def __init__(self, system: dict, lsmc_cfg: dict):
        self.physics = PVPhysics(system)
        self.degree = lsmc_cfg.get("basis_degree", 2)
        self.gamma = lsmc_cfg.get("gamma", 0.0)
        self.decompose_jumps = lsmc_cfg.get("decompose_jumps", True)

    def solve_day(self, sim: dict, ISR: float, lam: float, J: float) -> dict:
        """Solve the daily RBSDE on the simulated paths `sim` (from
        ForwardSDE.simulate_day). Returns a dict with all outputs."""
        M, N1 = sim["G"].shape
        N = sim["N"]
        dt = sim["times"][1] - sim["times"][0]
        dt_days = dt.total_seconds() / 86400.0
        T_horizon = (N * dt_days)                      # 1 day

        k = sim["k"]; T = sim["T"]; v = sim["v"]
        dW = sim["dW"]                                 # (M, N, 3) correlated
        P_AC = self.physics.ac_power(sim["G"], T, v)   # (M, N1)
        P_max = self.physics.p_max(ISR)
        Phi = P_max * (T_horizon - np.arange(N1) * dt_days)   # obstacle

        # ---- backward loop ----
        Y = np.zeros(M)      # Y_N = xi = 0
        V = np.zeros(M)      # V_N = Y_N + K_N
        Z = np.zeros((M, 3))
        ZG2 = np.zeros(N)
        ZT2 = np.zeros(N)
        Zv2 = np.zeros(N)
        U2 = np.zeros(N)     # jump component (per step)
        sig = sim["sigma"]
        L = np.asarray(sim["L"])
        alpha_next = None
        Z_prev = np.zeros((M, 3))
        for n in range(N - 1, -1, -1):
            X_n = np.column_stack([k[:, n], T[:, n], v[:, n]])
            B_n = build_basis(X_n, self.degree)
            # V_n = E[V_{n+1} + f_{n+1} dt | X_n]: regression coefficients,
            # f_{n+1} = P_AC_{n+1} - (gamma/2) |Z_{n+1}|^2
            f_next = P_AC[:, n + 1] - 0.5 * self.gamma * np.sum(Z_prev ** 2, axis=1)
            alpha_n = _ols(Y + f_next * dt_days, B_n)
            V = B_n @ alpha_n
            # Z via the gradient of V: Z = grad_x V . sigma(x)
            #   sigma(x) rows = diffusion of (k, T, v) per independent noise
            # (skip n = 0: all paths share the same initial state, the basis
            #  is rank deficient and the gradient is not identifiable)
            if n > 0:
                dVk, dVT, dVv = build_basis_grad(X_n, self.degree)
                dVk = dVk @ alpha_n; dVT = dVT @ alpha_n; dVv = dVv @ alpha_n
                sig_k = sig["k"] * np.sqrt(np.maximum(k[:, n] * (1 - k[:, n]), 0.0))
                for j in range(3):
                    Z[:, j] = (dVk * sig_k * L[0, j] + dVT * sig["T"] * L[1, j]
                               + dVv * sig["v"] * L[2, j])
            # jump component: Y_{n+1}(k_n + J) - Y_{n+1}(k_n), interpolated
            # with the regression coefficients of the next step
            if self.decompose_jumps and lam > 0 and alpha_next is not None:
                X_jump = np.column_stack([k[:, n] + J, T[:, n], v[:, n]])
                U_hat = build_basis(X_jump, self.degree) @ alpha_next - B_n @ alpha_next
                U2[n] = np.mean(U_hat ** 2) * (lam * dt_days)
            # obstacle projection (upper barrier, complementarity)
            Y = np.minimum(V, Phi[n])
            K = np.maximum(V - Phi[n], 0.0)
            alpha_next = alpha_n
            Z_prev = Z.copy()
            ZG2[n] = np.mean(Z[:, 0] ** 2)
            ZT2[n] = np.mean(Z[:, 1] ** 2)
            Zv2[n] = np.mean(Z[:, 2] ** 2)

        Y0 = float(np.mean(Y))          # expected deliverable energy (kWh)
        # K at n = 0 (all paths share X_0): total expected reflected energy
        B0 = build_basis(np.column_stack([k[:, 0], T[:, 0], v[:, 0]]), self.degree)
        V0 = float(np.mean(V))          # regression evaluated at X_0
        K0 = float(max(V0 - Phi[0], 0.0))

        # pathwise quantities (direct, physically exact)
        E_path = self.physics.deliverable_energy(sim["G"], T, v, dt_days, ISR)
        K_path = self.physics.clipped_energy(sim["G"], T, v, dt_days, ISR)

        # diffusive shares (normalized direct contributions)
        ZG = ZG2.sum() * dt_days; ZT = ZT2.sum() * dt_days; Zv = Zv2.sum() * dt_days
        jump = U2.sum() if (self.decompose_jumps and lam > 0) else 0.0
        total = ZG + ZT + Zv + jump
        shares = dict(G=ZG / total if total > 0 else 0.0,
                      T=ZT / total if total > 0 else 0.0,
                      v=Zv / total if total > 0 else 0.0,
                      jump=jump / total if total > 0 else 0.0,
                      diffusive_energy=ZG + ZT + Zv,
                      total=total)

        return dict(Y0=Y0, K0=K0, E_path=E_path, K_path=K_path,
                    shares=shares, P_max=P_max, T_horizon=T_horizon,
                    ZG2=ZG2, ZT2=ZT2, Zv2=Zv2)

    def solve_days(self, sims: list, ISR: float, lam: float, J: float) -> dict:
        """Solve over a list of simulated days; aggregate annual statistics."""
        res = [self.solve_day(s, ISR, lam, J) for s in sims]
        E_mean = np.mean([r["Y0"] for r in res])
        K_mean = np.mean([np.mean(r["K_path"]) for r in res])
        shares = {k_: float(np.mean([r["shares"][k_] for r in res]))
                  for k_ in res[0]["shares"]}
        E_all = np.concatenate([r["E_path"] for r in res])
        K_all = np.concatenate([r["K_path"] for r in res])
        Y0_days = np.array([r["Y0"] for r in res])
        return dict(E_mean=E_mean, K_mean=K_mean, shares=shares,
                    E_all=E_all, K_all=K_all, Y0_days=Y0_days,
                    n_days=len(res))
