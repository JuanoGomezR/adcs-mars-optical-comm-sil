"""Truth Plant & Orbital Environment (100 Hz continuous RK4 simulation).

Strictly decoupled from FlightSoftware. Propagates Mars 2-body orbit,
3D rigid-body attitude dynamics with 4 reaction wheels (physically consistent
torque & momentum saturation), gravity-gradient + synthetic residual disturbances,
and generates noisy/drifting sensor packets.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple
import numpy as np

import config as cfg
from math_utils import quat_mul, quat_normalize, quat_to_dcm, rotvec_to_quat


@dataclass(frozen=True)
class SensorPacket:
    """Discrete sensor packet delivered to FlightSoftware (no true attitude/rate/bias)."""
    t: float
    omega_meas: np.ndarray
    q_st_meas: Optional[np.ndarray]
    st_valid: bool
    r_sc_I: np.ndarray
    v_sc_I: np.ndarray
    r_geo_I: np.ndarray
    v_geo_I: np.ndarray
    h_w_meas: np.ndarray


class OrbitEnvironment:
    """Two-body Mars orbital propagator in common inertial frame I."""

    def __init__(self, t0: float = 0.0) -> None:
        r0, v0 = self._keplerian_to_cartesian(
            cfg.SMA_MARS, cfg.ECC_MARS, cfg.INC_MARS, cfg.RAAN_MARS, cfg.ARG_P_MARS, 0.0
        )
        self.t = t0
        self.r_I = r0
        self.v_I = v0

    @staticmethod
    def _keplerian_to_cartesian(
        a: float, e: float, inc: float, raan: float, argp: float, nu: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        p = a * (1.0 - e * e)
        r_mag = p / (1.0 + e * np.cos(nu))
        r_pqw = np.array([r_mag * np.cos(nu), r_mag * np.sin(nu), 0.0])
        v_pqw = np.sqrt(cfg.MU_MARS / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

        cO, sO = np.cos(raan), np.sin(raan)
        co, so = np.cos(argp), np.sin(argp)
        ci, si = np.cos(inc), np.sin(inc)

        R = np.array([
            [cO * co - sO * so * ci, -cO * so - sO * co * ci,  sO * si],
            [sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si],
            [so * si,                 co * si,                 ci],
        ])
        return R @ r_pqw, R @ v_pqw

    @staticmethod
    def _deriv(state: np.ndarray) -> np.ndarray:
        r = state[:3]
        v = state[3:]
        r_norm = np.linalg.norm(r)
        a_grav = -cfg.MU_MARS * r / (r_norm ** 3)
        return np.concatenate((v, a_grav))

    def step(self, dt: float) -> None:
        s = np.concatenate((self.r_I, self.v_I))
        k1 = self._deriv(s)
        k2 = self._deriv(s + 0.5 * dt * k1)
        k3 = self._deriv(s + 0.5 * dt * k2)
        k4 = self._deriv(s + dt * k3)
        s_next = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.r_I = s_next[:3]
        self.v_I = s_next[3:]
        self.t += dt


class TruthPlant:
    """Continuous-time 3D rigid-body + 4-RW truth plant with RK4 integration."""

    def __init__(
        self,
        q_bi_0: np.ndarray,
        omega_b_0: np.ndarray,
        h_w_0: Optional[np.ndarray] = None,
        b_g_0: Optional[np.ndarray] = None,
        seed: int = 42,
        include_disturbances: bool = True,
        external_disturbance_fn: Optional[Callable[[float], np.ndarray]] = None,
    ) -> None:
        self.t = 0.0
        self.q_bi = quat_normalize(q_bi_0)
        self.omega_b = np.array(omega_b_0, dtype=float)
        self.h_w = np.zeros(4, dtype=float) if h_w_0 is None else np.array(h_w_0, dtype=float)
        self.b_g_true = (
            cfg.GYRO_BIAS_TRUE_0.copy() if b_g_0 is None else np.array(b_g_0, dtype=float)
        )
        self.orbit = OrbitEnvironment(t0=0.0)
        self.rng = np.random.default_rng(seed)
        self.include_disturbances = include_disturbances
        self.external_disturbance_fn = external_disturbance_fn
        self.last_tau_d = np.zeros(3, dtype=float)
        self.last_tau_w = np.zeros(4, dtype=float)

    def compute_disturbance_torque(self, t: float, q_bi: np.ndarray, r_I: np.ndarray) -> np.ndarray:
        """Gravity-gradient + synthetic residual disturbance + optional external pulse."""
        tau_d = np.zeros(3, dtype=float)
        if self.include_disturbances:
            r_norm = np.linalg.norm(r_I)
            C_bi = quat_to_dcm(q_bi)
            r_hat_B = C_bi @ (r_I / r_norm)
            tau_gg = (3.0 * cfg.MU_MARS / (r_norm ** 3)) * np.cross(
                r_hat_B, cfg.J_BODY @ r_hat_B
            )
            # Synthetic oscillatory residual disturbance (~0.15 mN*m per axis)
            tau_res = 1.5e-4 * np.array([
                np.sin(0.015 * t + 0.3),
                np.cos(0.011 * t - 0.5),
                0.7 * np.sin(0.019 * t + 1.1),
            ])
            tau_d += tau_gg + tau_res

        if self.external_disturbance_fn is not None:
            tau_d += self.external_disturbance_fn(t)
        return tau_d

    @staticmethod
    def _effective_step_torque(tau_cmd: np.ndarray, h_w: np.ndarray, dt: float) -> np.ndarray:
        """Compute constant step-consistent wheel torque honoring +/-tau_max and +/-h_max.

        Ensures h_w + tau_eff * dt stays in [-H_RW_MAX, H_RW_MAX] without post-step
        clipping, preserving exact angular momentum exchange with the spacecraft body.
        """
        tau_sat = np.clip(tau_cmd, -cfg.TAU_RW_MAX, cfg.TAU_RW_MAX)
        h_next = np.clip(h_w + tau_sat * dt, -cfg.H_RW_MAX, cfg.H_RW_MAX)
        return (h_next - h_w) / dt

    def _dynamics_rhs(
        self, t: float, q: np.ndarray, w: np.ndarray, hw: np.ndarray, tau_w_eff: np.ndarray, r_I: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_n = quat_normalize(q)
        tau_d = self.compute_disturbance_torque(t, q_n, r_I)

        dq = 0.5 * quat_mul(q_n, np.array([0.0, w[0], w[1], w[2]]))
        total_h = cfg.J_BODY @ w + cfg.A_RW @ hw
        dw = cfg.J_BODY_INV @ (tau_d - cfg.A_RW @ tau_w_eff - np.cross(w, total_h))
        dhw = tau_w_eff
        return dq, dw, dhw

    def step(self, tau_w_cmd: np.ndarray, dt: float = cfg.DT_SIM) -> None:
        """Advance truth plant by one RK4 step with momentum-consistent saturation."""
        t0 = self.t
        q0 = self.q_bi
        w0 = self.omega_b
        hw0 = self.h_w
        r0 = self.orbit.r_I

        tau_w_eff = self._effective_step_torque(tau_w_cmd, hw0, dt)

        k1_q, k1_w, k1_h = self._dynamics_rhs(t0, q0, w0, hw0, tau_w_eff, r0)

        q_m1 = quat_normalize(q0 + 0.5 * dt * k1_q)
        k2_q, k2_w, k2_h = self._dynamics_rhs(
            t0 + 0.5 * dt, q_m1, w0 + 0.5 * dt * k1_w, hw0 + 0.5 * dt * k1_h, tau_w_eff, r0
        )

        q_m2 = quat_normalize(q0 + 0.5 * dt * k2_q)
        k3_q, k3_w, k3_h = self._dynamics_rhs(
            t0 + 0.5 * dt, q_m2, w0 + 0.5 * dt * k2_w, hw0 + 0.5 * dt * k2_h, tau_w_eff, r0
        )

        q_e = quat_normalize(q0 + dt * k3_q)
        k4_q, k4_w, k4_h = self._dynamics_rhs(
            t0 + dt, q_e, w0 + dt * k3_w, hw0 + dt * k3_h, tau_w_eff, r0
        )

        self.q_bi = quat_normalize(q0 + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q))
        self.omega_b = w0 + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        self.h_w = hw0 + (dt / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
        self.last_tau_w = tau_w_eff
        self.last_tau_d = self.compute_disturbance_torque(t0, self.q_bi, r0)

        self.orbit.step(dt)
        self.t += dt

    def sample_sensors(
        self,
        dt_fsw: float = cfg.DT_FSW,
        outage_windows: Sequence[Tuple[float, float]] = (),
        advance_bias: bool = True,
    ) -> SensorPacket:
        """Generate corrupted gyro + intermittent star tracker packet at FSW rate."""
        if advance_bias:
            self.b_g_true += self.rng.normal(0.0, cfg.GYRO_RRW * np.sqrt(dt_fsw), size=3)
        eta_g = self.rng.normal(0.0, cfg.GYRO_ARW / np.sqrt(dt_fsw), size=3)
        omega_meas = self.omega_b + self.b_g_true + eta_g

        st_tick = (int(round(self.t / dt_fsw)) % int(round(cfg.DT_ST / dt_fsw))) == 0
        in_outage = any(t_start <= self.t <= t_end for (t_start, t_end) in outage_windows)
        st_valid = st_tick and (not in_outage)

        if st_valid:
            noise_vec = self.rng.normal(0.0, cfg.ST_SIGMA)
            q_st_meas = quat_normalize(quat_mul(self.q_bi, rotvec_to_quat(noise_vec)))
        else:
            q_st_meas = None

        # Rectilinear GEO-A relative motion approximation (valid over short passes)
        r_geo = cfg.R_GEO_I + cfg.V_GEO_I * self.t
        return SensorPacket(
            t=self.t,
            omega_meas=omega_meas,
            q_st_meas=q_st_meas,
            st_valid=st_valid,
            r_sc_I=self.orbit.r_I.copy(),
            v_sc_I=self.orbit.v_I.copy(),
            r_geo_I=r_geo,
            v_geo_I=cfg.V_GEO_I.copy(),
            h_w_meas=self.h_w.copy(),
        )
