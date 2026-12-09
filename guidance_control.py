"""Light-time-corrected optical guidance & nonlinear quaternion tracking controller."""

from typing import Optional, Tuple
import numpy as np

import config as cfg
from math_utils import dcm_to_quat, quat_conj, quat_mul, quat_to_dcm


def compute_reference_attitude(
    r_sc_I: np.ndarray,
    v_sc_I: np.ndarray,
    r_geo_I: np.ndarray,
    v_geo_I: np.ndarray,
    q_ref_prev: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute desired q_BI_ref aligning +z_B with light-time-corrected LOS to GEO-A.

    Returns:
        q_ref: scalar-first quaternion q_BI_ref
        los_I: unit light-time-corrected line-of-sight vector in inertial frame I
    """
    rho = r_geo_I - r_sc_I
    lt = np.linalg.norm(rho) / cfg.C_LIGHT
    rho_pa = rho + (v_geo_I - v_sc_I) * lt
    z_ref_I = rho_pa / np.linalg.norm(rho_pa)

    h_orb = np.cross(r_sc_I, v_sc_I)
    h_norm = np.linalg.norm(h_orb)
    sec = h_orb / h_norm if h_norm > 1e-9 else np.array([0.0, 0.0, 1.0])

    y_tmp = np.cross(z_ref_I, sec)
    if np.linalg.norm(y_tmp) < 1e-6:
        y_tmp = np.cross(z_ref_I, np.array([0.0, 1.0, 0.0]))
    y_ref_I = y_tmp / np.linalg.norm(y_tmp)
    x_ref_I = np.cross(y_ref_I, z_ref_I)

    C_IB_ref = np.column_stack((x_ref_I, y_ref_I, z_ref_I))
    C_BI_ref = C_IB_ref.T
    q_ref = dcm_to_quat(C_BI_ref)
    if q_ref_prev is not None and np.dot(q_ref, q_ref_prev) < 0.0:
        q_ref = -q_ref
    return q_ref, z_ref_I


class GuidanceAndControl:
    """Reference rate/acceleration differentiation + slew-rate-limited quaternion controller."""

    def __init__(self, dt_fsw: float = cfg.DT_FSW, omega_slew_max: float = cfg.OMEGA_SLEW_MAX) -> None:
        self.dt = dt_fsw
        self.omega_slew_max = omega_slew_max
        self.q_ref_prev: Optional[np.ndarray] = None
        self.omega_ref_prev = np.zeros(3, dtype=float)

    def _compute_ref_kinematics(self, q_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.q_ref_prev is None:
            self.q_ref_prev = q_ref.copy()
            return np.zeros(3, dtype=float), np.zeros(3, dtype=float)

        dq = quat_mul(quat_conj(self.q_ref_prev), q_ref)
        if dq[0] < 0.0:
            dq = -dq
        sin_half = float(np.linalg.norm(dq[1:4]))
        if sin_half < 1e-12:
            omega_ref = (2.0 / self.dt) * dq[1:4]
        else:
            ang = 2.0 * np.arctan2(sin_half, dq[0])
            omega_ref = (ang / self.dt) * (dq[1:4] / sin_half)

        alpha_ref = (omega_ref - self.omega_ref_prev) / self.dt
        self.q_ref_prev = q_ref.copy()
        self.omega_ref_prev = omega_ref.copy()
        return omega_ref, alpha_ref

    def compute_wheel_torque(
        self,
        q_hat: np.ndarray,
        omega_hat: np.ndarray,
        h_w_meas: np.ndarray,
        r_sc_I: np.ndarray,
        v_sc_I: np.ndarray,
        r_geo_I: np.ndarray,
        v_geo_I: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute saturated 4-RW torque command with slew-rate limiting for large acquisitions."""
        q_ref, los_I = compute_reference_attitude(
            r_sc_I, v_sc_I, r_geo_I, v_geo_I, self.q_ref_prev
        )
        omega_ref, alpha_ref = self._compute_ref_kinematics(q_ref)

        q_e = quat_mul(quat_conj(q_ref), q_hat)
        if q_e[0] < 0.0:
            q_e = -q_e

        C_e = quat_to_dcm(q_e)
        omega_ref_B = C_e @ omega_ref
        alpha_ref_B = C_e @ alpha_ref
        omega_e = omega_hat - omega_ref_B

        # Velocity-limited quaternion feedback (reduces to -Kp*qe - Kd*we for small angles)
        omega_cmd_err = (cfg.KP_CTRL / cfg.KD_CTRL) * q_e[1:4]
        cmd_norm = float(np.linalg.norm(omega_cmd_err))
        if cmd_norm > self.omega_slew_max:
            omega_cmd_err = omega_cmd_err * (self.omega_slew_max / cmd_norm)

        total_h_hat = cfg.J_BODY @ omega_hat + cfg.A_RW @ h_w_meas
        tau_body_desired = (
            -cfg.KD_CTRL * (omega_e + omega_cmd_err)
            + cfg.J_BODY @ alpha_ref_B
            + np.cross(omega_hat, total_h_hat)
        )
        tau_w_cmd = cfg.A_RW_PINV @ (-tau_body_desired)
        tau_w_cmd = np.clip(tau_w_cmd, -cfg.TAU_RW_MAX, cfg.TAU_RW_MAX)
        return tau_w_cmd, q_ref, los_I
