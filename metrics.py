"""Performance metrics and publication-quality plotting for ADCS SIL."""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from math_utils import quat_conj, quat_mul, quat_to_dcm


def compute_boresight_error(q_bi_true: np.ndarray, los_I: np.ndarray) -> float:
    """Angle [rad] between true body +z_B boresight and desired light-time LOS."""
    C_bi = quat_to_dcm(q_bi_true)
    z_body_I = C_bi.T @ cfg.BORESIGHT_BODY
    cos_ang = np.clip(np.dot(z_body_I, los_I), -1.0, 1.0)
    return float(np.arccos(cos_ang))


def compute_estimation_error_vec(q_bi_true: np.ndarray, q_hat: np.ndarray) -> np.ndarray:
    """Attitude estimation error vector delta_theta [rad] such that q_true = q_hat (x) dq."""
    dq = quat_mul(quat_conj(q_hat), q_bi_true)
    if dq[0] < 0.0:
        dq = -dq
    return 2.0 * dq[1:4]


def compute_settling_time(
    t: np.ndarray,
    boresight_err: np.ndarray,
    threshold: float = cfg.MAX_BORESIGHT_ERR_RAD,
) -> Optional[float]:
    """First time after which boresight error remains <= threshold until end of run."""
    violations = np.where(boresight_err > threshold)[0]
    if len(violations) == 0:
        return float(t[0])
    last_viol = int(violations[-1])
    if last_viol + 1 >= len(t):
        return None
    return float(t[last_viol + 1])


def summarize_metrics(
    name: str,
    data: Dict[str, np.ndarray],
    eval_start_s: float = 0.0,
) -> Dict[str, float]:
    """Compute scalar KPIs distinguishing full-run vs. post-settling evaluation windows."""
    t = data["t"]
    b_err = data["boresight_err"]
    est_err_norm = np.linalg.norm(data["est_err"], axis=1)
    bias_err_norm = np.linalg.norm(data["b_g_true"] - data["b_g_hat"], axis=1)
    tau_cmd = data["tau_w_cmd"]
    tau_app = data["tau_w_applied"]
    h_w = data["h_w"]

    mask = t >= eval_start_s
    b_eval = b_err[mask]
    est_eval = est_err_norm[mask]
    t_settle = compute_settling_time(t, b_err)

    return {
        "scenario": name,
        "eval_window": f"{eval_start_s:.0f}-{t[-1]:.0f}s",
        "settling_time_s": t_settle if t_settle is not None else -1.0,
        "rms_boresight_mrad": float(np.sqrt(np.mean(b_eval ** 2)) * 1e3),
        "max_boresight_eval_mrad": float(np.max(b_eval) * 1e3),
        "pct_5mrad_eval": float(np.mean(b_eval <= cfg.MAX_BORESIGHT_ERR_RAD) * 100.0),
        "pct_5mrad_global": float(np.mean(b_err <= cfg.MAX_BORESIGHT_ERR_RAD) * 100.0),
        "rms_est_err_urad": float(np.sqrt(np.mean(est_eval ** 2)) * 1e6),
        "final_bias_err_urads": float(bias_err_norm[-1] * 1e6),
        "peak_tau_cmd_Nm": float(np.max(np.abs(tau_cmd))),
        "peak_tau_app_Nm": float(np.max(np.abs(tau_app))),
        "peak_h_rw_Nms": float(np.max(np.abs(h_w))),
        "max_quat_norm_err": float(np.max(data["quat_norm_err"])),
    }


def save_scenario_plots(
    name: str,
    title: str,
    data: Dict[str, np.ndarray],
    out_dir: Path,
    shaded_windows: Sequence[Tuple[float, float, str]] = (),
) -> Path:
    """Generate 3x2 engineering summary plot (boresight, MEKF attitude, gyro bias, torques, H_w)."""
    t = data["t"]
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.6), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.985)

    # 1. Boresight Error
    ax = axes[0, 0]
    ax.plot(t, data["boresight_err"] * 1e3, color="#1f4e79", lw=1.6, label="Boresight Error")
    ax.axhline(cfg.MAX_BORESIGHT_ERR_RAD * 1e3, color="#c0392b", ls="--", lw=1.2, label="5 mrad Limit")
    for t0, t1, lbl in shaded_windows:
        ax.axvspan(t0, t1, color="#f39c12", alpha=0.18, label=lbl)
    ax.set_ylabel("Boresight Error [mrad]")
    ax.set_title("Pointing Performance")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # 2. MEKF Attitude Estimation Error + 3-sigma
    ax = axes[0, 1]
    est_urad = data["est_err"] * 1e6
    sig3_urad = data["std_3sigma"][:, :3] * 1e6
    colors = ["#1b7837", "#2b83ba", "#762a83"]
    labels = ["x", "y", "z"]
    for i in range(3):
        ax.plot(t, est_urad[:, i], color=colors[i], lw=1.0, alpha=0.9, label=f"$\\delta\\theta_{labels[i]}$")
        ax.plot(t, sig3_urad[:, i], color=colors[i], ls=":", lw=0.9, alpha=0.7)
        ax.plot(t, -sig3_urad[:, i], color=colors[i], ls=":", lw=0.9, alpha=0.7)
    for t0, t1, _ in shaded_windows:
        ax.axvspan(t0, t1, color="#f39c12", alpha=0.15)
    ax.set_ylabel("Attitude Est. Error [$\\mu$rad]")
    ax.set_title("MEKF Attitude Error & $\\pm 3\\sigma$ Envelope")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=3)

    # 3. MEKF Gyro Bias Error + 3-sigma
    ax = axes[1, 0]
    bias_err_urads = (data["b_g_true"] - data["b_g_hat"]) * 1e6
    sig3_bg_urads = data["std_3sigma"][:, 3:6] * 1e6
    for i in range(3):
        ax.plot(t, bias_err_urads[:, i], color=colors[i], lw=1.1, label=f"$\\delta b_{{g,{labels[i]}}}$")
        ax.plot(t, sig3_bg_urads[:, i], color=colors[i], ls=":", lw=0.9, alpha=0.7)
        ax.plot(t, -sig3_bg_urads[:, i], color=colors[i], ls=":", lw=0.9, alpha=0.7)
    for t0, t1, _ in shaded_windows:
        ax.axvspan(t0, t1, color="#f39c12", alpha=0.15)
    ax.set_ylabel("Gyro Bias Error [$\\mu$rad/s]")
    ax.set_title("MEKF Gyro Bias Estimation Error & $\\pm 3\\sigma$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=3)

    # 4. Gyro Bias True vs Estimated
    ax = axes[1, 1]
    for i in range(3):
        ax.plot(t, data["b_g_true"][:, i] * 1e6, color=colors[i], ls="--", lw=1.1, alpha=0.8, label=f"$b_{{g,{labels[i]},\\text{{true}}}}$")
        ax.plot(t, data["b_g_hat"][:, i] * 1e6, color=colors[i], lw=1.2, label=f"$\\hat{{b}}_{{g,{labels[i]}}}$")
    for t0, t1, _ in shaded_windows:
        ax.axvspan(t0, t1, color="#f39c12", alpha=0.15)
    ax.set_ylabel("Gyro Bias [$\\mu$rad/s]")
    ax.set_title("True vs. Estimated Gyro Bias")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right", ncol=3)

    # 5. Reaction Wheel Torques (Applied vs Commanded)
    ax = axes[2, 0]
    for i in range(4):
        ax.plot(t, data["tau_w_applied"][:, i], lw=1.1, label=f"RW{i+1} (app)")
    ax.axhline(cfg.TAU_RW_MAX, color="#c0392b", ls="--", lw=1.0, label="$\\pm\\tau_{\\max}$")
    ax.axhline(-cfg.TAU_RW_MAX, color="#c0392b", ls="--", lw=1.0)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Wheel Torque [N$\\cdot$m]")
    ax.set_title("Applied Reaction Wheel Torques")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=3)

    # 6. Reaction Wheel Angular Momentum
    ax = axes[2, 1]
    for i in range(4):
        ax.plot(t, data["h_w"][:, i], lw=1.2, label=f"RW{i+1}")
    ax.axhline(cfg.H_RW_MAX, color="#c0392b", ls="--", lw=1.0, label="$\\pm h_{\\max}$")
    ax.axhline(-cfg.H_RW_MAX, color="#c0392b", ls="--", lw=1.0)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Wheel Momentum [N$\\cdot$m$\\cdot$s]")
    ax.set_title("Reaction Wheel Momentum Storage")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / f"{name}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
