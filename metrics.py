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


def compute_optical_pointing_loss_db(boresight_err: np.ndarray) -> np.ndarray:
    """Simplified coarse-PAT optical pointing loss [dB] relative to 5 mrad capture FOV."""
    l_pt = np.exp(-2.0 * (boresight_err / cfg.PAT_FOV_REF_RAD) ** 2)
    return -10.0 * np.log10(np.maximum(l_pt, 1e-12))


def summarize_metrics(name: str, data: Dict[str, np.ndarray], steady_start_s: float = 0.0) -> Dict[str, float]:
    """Compute scalar KPIs for a simulation run."""
    t = data["t"]
    b_err = data["boresight_err"]
    est_err_norm = np.linalg.norm(data["est_err"], axis=1)
    tau_w = data["tau_w"]
    h_w = data["h_w"]
    loss_db = compute_optical_pointing_loss_db(b_err)

    mask = t >= steady_start_s
    b_steady = b_err[mask]
    est_steady = est_err_norm[mask]
    loss_steady = loss_db[mask]
    t_settle = compute_settling_time(t, b_err)

    return {
        "scenario": name,
        "settling_time_s": t_settle if t_settle is not None else -1.0,
        "rms_boresight_mrad": float(np.sqrt(np.mean(b_steady ** 2)) * 1e3),
        "max_boresight_mrad": float(np.max(b_steady) * 1e3),
        "pct_within_5mrad": float(np.mean(b_steady <= cfg.MAX_BORESIGHT_ERR_RAD) * 100.0),
        "rms_est_err_urad": float(np.sqrt(np.mean(est_steady ** 2)) * 1e6),
        "peak_tau_rw_Nm": float(np.max(np.abs(tau_w))),
        "peak_h_rw_Nms": float(np.max(np.abs(h_w))),
        "mean_opt_loss_dB": float(np.mean(loss_steady)),
        "max_quat_norm_err": float(np.max(data["quat_norm_err"])),
    }


def save_scenario_plots(
    name: str,
    title: str,
    data: Dict[str, np.ndarray],
    out_dir: Path,
    shaded_windows: Sequence[Tuple[float, float, str]] = (),
) -> Path:
    """Generate 4-panel engineering summary plot for a scenario."""
    t = data["t"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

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
    ax.set_title("MEKF Error & $\\pm 3\\sigma$ Envelope")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=3)

    ax = axes[1, 0]
    for i in range(4):
        ax.plot(t, data["tau_w"][:, i], lw=1.1, label=f"RW{i+1}")
    ax.axhline(cfg.TAU_RW_MAX, color="#c0392b", ls="--", lw=1.0, label="$\\pm\\tau_{\\max}$")
    ax.axhline(-cfg.TAU_RW_MAX, color="#c0392b", ls="--", lw=1.0)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Wheel Torque [N$\\cdot$m]")
    ax.set_title("Reaction Wheel Torques")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=3)

    ax = axes[1, 1]
    for i in range(4):
        ax.plot(t, data["h_w"][:, i], lw=1.2, label=f"RW{i+1}")
    ax.axhline(cfg.H_RW_MAX, color="#c0392b", ls="--", lw=1.0, label="$\\pm h_{\\max}$")
    ax.axhline(-cfg.H_RW_MAX, color="#c0392b", ls="--", lw=1.0)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Wheel Momentum [N$\\cdot$m$\\cdot$s]")
    ax.set_title("Reaction Wheel Momentum Storage")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = out_dir / f"{name}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
