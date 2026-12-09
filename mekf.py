"""Multiplicative Extended Kalman Filter (MEKF) for Attitude & Gyro Bias.

Error state: dx = [delta_theta (3), delta_b_g (3)]^T
Reference: Markley & Crassidis (2014), Fundamentals of Spacecraft Attitude
Determination and Control, Ch. 6.
"""

from typing import Optional
import numpy as np

import config as cfg
from math_utils import quat_conj, quat_mul, quat_normalize, rotvec_to_quat, skew


class MEKF:
    """6-state Multiplicative Extended Kalman Filter (attitude error + gyro bias)."""

    def __init__(
        self,
        q_init: np.ndarray,
        b_g_init: Optional[np.ndarray] = None,
        sigma_theta_0: float = np.deg2rad(2.0),
        sigma_bg_0: float = 1.0e-4,
    ) -> None:
        self.q_hat = quat_normalize(q_init)
        self.b_g_hat = np.zeros(3, dtype=float) if b_g_init is None else np.array(b_g_init, dtype=float)
        self.P = np.diag([sigma_theta_0 ** 2] * 3 + [sigma_bg_0 ** 2] * 3)
        self.R_st = np.diag(cfg.ST_SIGMA ** 2)
        self.H = np.hstack((np.eye(3), np.zeros((3, 3))))

    def predict(self, omega_meas: np.ndarray, dt: float) -> np.ndarray:
        """Propagate nominal quaternion and error covariance using gyro measurement."""
        omega_hat = omega_meas - self.b_g_hat
        self.q_hat = quat_normalize(quat_mul(self.q_hat, rotvec_to_quat(omega_hat * dt)))

        F = np.zeros((6, 6), dtype=float)
        F[:3, :3] = -skew(omega_hat)
        F[:3, 3:] = -np.eye(3)

        Phi = np.eye(6) + F * dt + 0.5 * (F @ F) * (dt ** 2)

        sv2 = cfg.GYRO_ARW ** 2
        su2 = cfg.GYRO_RRW ** 2
        Q = np.zeros((6, 6), dtype=float)
        Q[:3, :3] = (sv2 * dt + (1.0 / 3.0) * su2 * (dt ** 3)) * np.eye(3)
        Q[:3, 3:] = (-0.5 * su2 * (dt ** 2)) * np.eye(3)
        Q[3:, :3] = Q[:3, 3:]
        Q[3:, 3:] = (su2 * dt) * np.eye(3)

        self.P = Phi @ self.P @ Phi.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        return omega_hat

    def update(self, q_st_meas: np.ndarray) -> None:
        """Multiplicative measurement update with Joseph covariance & reset Jacobian."""
        dq_m = quat_mul(quat_conj(self.q_hat), quat_normalize(q_st_meas))
        if dq_m[0] < 0.0:
            dq_m = -dq_m

        y = 2.0 * dq_m[1:4]
        S = self.H @ self.P @ self.H.T + self.R_st
        K = self.P @ self.H.T @ np.linalg.inv(S)
        dx = K @ y

        I6 = np.eye(6)
        IKH = I6 - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R_st @ K.T

        delta_theta = dx[:3]
        delta_bg = dx[3:]
        self.q_hat = quat_normalize(quat_mul(self.q_hat, rotvec_to_quat(delta_theta)))
        self.b_g_hat = self.b_g_hat + delta_bg

        # Multiplicative error-state reset transformation (Markley & Crassidis, 2014)
        G = np.eye(6)
        G[:3, :3] = np.eye(3) - 0.5 * skew(delta_theta)
        self.P = G @ self.P @ G.T
        self.P = 0.5 * (self.P + self.P.T)

    def get_std_3sigma(self) -> np.ndarray:
        """Return 3-sigma uncertainty bounds for [theta_x, theta_y, theta_z, bg_x, bg_y, bg_z]."""
        return 3.0 * np.sqrt(np.maximum(np.diag(self.P), 0.0))
