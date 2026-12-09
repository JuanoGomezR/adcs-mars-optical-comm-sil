"""Quaternion, DCM, and SO(3) utilities using scalar-first convention.

Convention:
- q_BI = [q0, q1, q2, q3]^T maps inertial frame I to body frame B:
  v_B = C_BI(q_BI) @ v_I
- Kinematics: dq_BI/dt = 0.5 * q_BI (x) [0, omega_B]^T
"""

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix [v]_x."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([
        [0.0, -z,   y],
        [  z, 0.0, -x],
        [ -y,   x, 0.0],
    ], dtype=float)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize a scalar-first quaternion to unit length."""
    q_arr = np.asarray(q, dtype=float)
    n = np.linalg.norm(q_arr)
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q_arr / n


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate q* = [q0, -q_v]."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product p (x) q for scalar-first quaternions."""
    p0, p1, p2, p3 = p
    q0, q1, q2, q3 = q
    return np.array([
        p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
        p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
        p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
        p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
    ], dtype=float)


def quat_to_dcm(q_bi: np.ndarray) -> np.ndarray:
    """Convert scalar-first q_BI to DCM C_BI (v_B = C_BI @ v_I)."""
    q = quat_normalize(q_bi)
    q0 = q[0]
    qv = q[1:4]
    return (
        (q0 * q0 - np.dot(qv, qv)) * np.eye(3)
        + 2.0 * np.outer(qv, qv)
        - 2.0 * q0 * skew(qv)
    )


def dcm_to_quat(C: np.ndarray) -> np.ndarray:
    """Convert DCM C_BI to scalar-first quaternion q_BI via Shepperd's method."""
    tr = np.trace(C)
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q0 = 0.25 * s
        q1 = (C[1, 2] - C[2, 1]) / s
        q2 = (C[2, 0] - C[0, 2]) / s
        q3 = (C[0, 1] - C[1, 0]) / s
    elif C[0, 0] > C[1, 1] and C[0, 0] > C[2, 2]:
        s = 2.0 * np.sqrt(1.0 + C[0, 0] - C[1, 1] - C[2, 2])
        q0 = (C[1, 2] - C[2, 1]) / s
        q1 = 0.25 * s
        q2 = (C[0, 1] + C[1, 0]) / s
        q3 = (C[0, 2] + C[2, 0]) / s
    elif C[1, 1] > C[2, 2]:
        s = 2.0 * np.sqrt(1.0 + C[1, 1] - C[0, 0] - C[2, 2])
        q0 = (C[2, 0] - C[0, 2]) / s
        q1 = (C[0, 1] + C[1, 0]) / s
        q2 = 0.25 * s
        q3 = (C[1, 2] + C[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + C[2, 2] - C[0, 0] - C[1, 1])
        q0 = (C[0, 1] - C[1, 0]) / s
        q1 = (C[0, 2] + C[2, 0]) / s
        q2 = (C[1, 2] + C[2, 1]) / s
        q3 = 0.25 * s

    q = quat_normalize(np.array([q0, q1, q2, q3], dtype=float))
    if q[0] < 0.0:
        q = -q
    return q


def rotvec_to_quat(theta: np.ndarray) -> np.ndarray:
    """Exact exponential map from rotation vector theta [rad] to scalar-first quaternion."""
    ang = float(np.linalg.norm(theta))
    if ang < 1e-12:
        q = np.array([1.0, 0.5 * theta[0], 0.5 * theta[1], 0.5 * theta[2]], dtype=float)
        return quat_normalize(q)
    half = 0.5 * ang
    axis = theta / ang
    return np.concatenate(([np.cos(half)], np.sin(half) * axis))


def quat_error_angle(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Total geodesic rotation angle [rad] between two quaternions."""
    qe = quat_mul(quat_conj(q_a), q_b)
    if qe[0] < 0.0:
        qe = -qe
    return float(2.0 * np.arccos(np.clip(qe[0], -1.0, 1.0)))
