"""Single-command reproducible SIL master script.

Executes the three proposal scenarios + 1-orbit momentum check:
1. Acquisition (large initial attitude + rate error)
2. Continuous Tracking (orbital pass with point-ahead + 45 s Star Tracker outage)
3. Disturbance Rejection (impulsive external torque during active tracking)
4. Full-Orbit Momentum Accumulation Check (1 Keplerian orbit = 6769.47 s)

Saves all figures and summary metrics into results/.
"""

import csv
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple
import numpy as np

import config as cfg
from environment_plant import OrbitEnvironment, TruthPlant
from flight_software import FlightSoftware
from guidance_control import compute_reference_attitude
from math_utils import quat_mul, rotvec_to_quat
from metrics import (
    compute_boresight_error,
    compute_estimation_error_vec,
    save_scenario_plots,
    summarize_metrics,
)


def run_sil_simulation(
    duration_s: float,
    q_init_offset_rad: np.ndarray,
    omega_init_B: np.ndarray,
    outage_windows: Sequence[Tuple[float, float]] = (),
    external_disturbance_fn: Optional[Callable[[float], np.ndarray]] = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Run coupled TruthPlant (100 Hz) + FlightSoftware (10 Hz) closed-loop SIL."""
    orb0 = OrbitEnvironment(t0=0.0)
    q_ref_0, _ = compute_reference_attitude(
        orb0.r_I, orb0.v_I, cfg.R_GEO_I, cfg.V_GEO_I
    )
    q_true_0 = quat_mul(q_ref_0, rotvec_to_quat(q_init_offset_rad))

    plant = TruthPlant(
        q_bi_0=q_true_0,
        omega_b_0=omega_init_B,
        seed=seed,
        include_disturbances=True,
        external_disturbance_fn=external_disturbance_fn,
    )
    # Initialize FSW from an initial simulated Star Tracker measurement (no truth leak)
    init_pkt = plant.sample_sensors(dt_fsw=cfg.DT_FSW, advance_bias=False)
    q_est_0 = init_pkt.q_st_meas if init_pkt.q_st_meas is not None else q_ref_0
    fsw = FlightSoftware(q_init_est=q_est_0, b_g_init_est=np.zeros(3), dt_fsw=cfg.DT_FSW)

    n_fsw = int(round(duration_s / cfg.DT_FSW))
    t_arr = np.zeros(n_fsw)
    b_err_arr = np.zeros(n_fsw)
    est_err_arr = np.zeros((n_fsw, 3))
    std3_arr = np.zeros((n_fsw, 6))
    b_g_true_arr = np.zeros((n_fsw, 3))
    b_g_hat_arr = np.zeros((n_fsw, 3))
    tau_cmd_arr = np.zeros((n_fsw, 4))
    tau_app_arr = np.zeros((n_fsw, 4))
    h_w_arr = np.zeros((n_fsw, 4))
    q_norm_err_arr = np.zeros(n_fsw)

    for k in range(n_fsw):
        pkt = plant.sample_sensors(dt_fsw=cfg.DT_FSW, outage_windows=outage_windows)
        cmd = fsw.step(pkt)

        t_arr[k] = plant.t
        b_err_arr[k] = compute_boresight_error(plant.q_bi, cmd.los_I)
        est_err_arr[k] = compute_estimation_error_vec(plant.q_bi, cmd.q_hat)
        std3_arr[k] = cmd.std_3sigma
        b_g_true_arr[k] = plant.b_g_true.copy()
        b_g_hat_arr[k] = cmd.b_g_hat.copy()
        tau_cmd_arr[k] = cmd.tau_w_cmd
        h_w_arr[k] = plant.h_w.copy()
        q_norm_err_arr[k] = abs(np.linalg.norm(plant.q_bi) - 1.0)

        app_substeps = []
        for _ in range(cfg.FSW_SUBSTEPS):
            plant.step(cmd.tau_w_cmd, dt=cfg.DT_SIM)
            app_substeps.append(plant.last_tau_w.copy())
        tau_app_arr[k] = np.mean(app_substeps, axis=0)

    return {
        "t": t_arr,
        "boresight_err": b_err_arr,
        "est_err": est_err_arr,
        "std_3sigma": std3_arr,
        "b_g_true": b_g_true_arr,
        "b_g_hat": b_g_hat_arr,
        "tau_w_cmd": tau_cmd_arr,
        "tau_w_applied": tau_app_arr,
        "h_w": h_w_arr,
        "quat_norm_err": q_norm_err_arr,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []

    # Case 1: Large-Angle Acquisition
    print("[1/4] Running Case 1: Acquisition...")
    d1 = run_sil_simulation(
        duration_s=320.0,
        q_init_offset_rad=np.deg2rad([18.0, -14.0, 10.0]),
        omega_init_B=np.array([0.008, -0.006, 0.005]),
        seed=101,
    )
    summaries.append(summarize_metrics("1_Acquisition", d1, eval_start_s=240.0))
    save_scenario_plots(
        "case1_acquisition",
        "Case 1: Large-Angle Optical Acquisition (100 Hz Plant / 10 Hz FSW)",
        d1,
        out_dir,
    )

    # Case 2: Continuous Tracking with 45 s Star Tracker Outage
    print("[2/4] Running Case 2: Continuous Tracking (with 45 s ST Outage)...")
    outages = [(180.0, 225.0)]
    d2 = run_sil_simulation(
        duration_s=400.0,
        q_init_offset_rad=np.deg2rad([0.2, -0.15, 0.1]),
        omega_init_B=np.zeros(3),
        outage_windows=outages,
        seed=202,
    )
    summaries.append(summarize_metrics("2_Continuous_Tracking", d2, eval_start_s=20.0))
    save_scenario_plots(
        "case2_tracking",
        "Case 2: Continuous Point-Ahead Tracking & Star Tracker Outage",
        d2,
        out_dir,
        shaded_windows=[(180.0, 225.0, "Star Tracker Outage")],
    )

    # Case 3: Disturbance Rejection (0.04 N*m external pulse for 4 s)
    print("[3/4] Running Case 3: Disturbance Rejection...")
    def pulse_disturbance(t: float) -> np.ndarray:
        if 60.0 <= t <= 64.0:
            return np.array([0.04, -0.03, 0.015])
        return np.zeros(3)

    d3 = run_sil_simulation(
        duration_s=160.0,
        q_init_offset_rad=np.deg2rad([0.1, 0.1, -0.1]),
        omega_init_B=np.zeros(3),
        external_disturbance_fn=pulse_disturbance,
        seed=303,
    )
    summaries.append(summarize_metrics("3_Disturbance_Rejection", d3, eval_start_s=20.0))
    save_scenario_plots(
        "case3_disturbance_rejection",
        "Case 3: External Disturbance Pulse Rejection",
        d3,
        out_dir,
        shaded_windows=[(60.0, 64.0, "Disturbance Pulse")],
    )
    post_pulse_mask = d3["t"] >= 60.0
    post_pulse_peak_mrad = float(np.max(d3["boresight_err"][post_pulse_mask]) * 1e3)
    rec_idx = np.where((d3["t"] >= 64.0) & (d3["boresight_err"] <= 0.2e-3))[0]
    rec_time = float(d3["t"][rec_idx[0]] - 64.0) if len(rec_idx) > 0 else -1.0

    # Case 4: Full 1-Orbit Momentum Accumulation Check (T = 6769.47 s)
    t_orbit = 2.0 * np.pi * np.sqrt((cfg.SMA_MARS ** 3) / cfg.MU_MARS)
    print(f"[4/4] Running 1-Orbit Momentum Check (T = {t_orbit:.2f} s)...")
    d4 = run_sil_simulation(
        duration_s=t_orbit,
        q_init_offset_rad=np.zeros(3),
        omega_init_B=np.zeros(3),
        seed=404,
    )
    summaries.append(summarize_metrics("4_Full_Orbit", d4, eval_start_s=20.0))

    csv_path = out_dir / "metrics_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("\n=== SIL Simulation Summary ===")
    for row in summaries:
        print(
            f"{row['scenario']} ({row['eval_window']}): settle={row['settling_time_s']:.2f}s | "
            f"RMS={row['rms_boresight_mrad']:.4f} mrad | "
            f"<=5mrad(eval/global)={row['pct_5mrad_eval']:.2f}%/{row['pct_5mrad_global']:.2f}% | "
            f"EstRMS={row['rms_est_err_urad']:.2f} urad | "
            f"PeakTauApp={row['peak_tau_app_Nm']:.3f} Nm | "
            f"PeakH={row['peak_h_rw_Nms']:.3f} Nms"
        )
    print(f"Case 3 post-pulse peak: {post_pulse_peak_mrad:.3f} mrad, recovery (<0.2 mrad): {rec_time:.1f} s")
    print(f"1-Orbit final h_w: {np.round(d4['h_w'][-1], 4)} Nms (norm: {np.linalg.norm(d4['h_w'][-1]):.4f} Nms)")


if __name__ == "__main__":
    main()
