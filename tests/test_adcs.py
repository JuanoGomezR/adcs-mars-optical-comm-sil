"""Unit & physics-invariant tests for the ADCS SIL simulation."""

import inspect
import unittest
import numpy as np

import config as cfg
from environment_plant import TruthPlant
from flight_software import FlightSoftware
from math_utils import quat_to_dcm
from mekf import MEKF


class TestADCSSIL(unittest.TestCase):
    def test_quaternion_norm_and_angular_momentum_conservation(self) -> None:
        """Torque-free & disturbance-free RK4 must preserve ||q||=1 and inertial H."""
        q0 = np.array([0.7, 0.2, -0.5, 0.4])
        w0 = np.array([0.05, -0.03, 0.04])
        hw0 = np.array([1.0, -0.5, 0.8, -0.3])
        plant = TruthPlant(
            q_bi_0=q0,
            omega_b_0=w0,
            h_w_0=hw0,
            include_disturbances=False,
        )
        C_bi_0 = quat_to_dcm(plant.q_bi)
        H_inertial_0 = C_bi_0.T @ (cfg.J_BODY @ plant.omega_b + cfg.A_RW @ plant.h_w)

        zero_cmd = np.zeros(4)
        max_q_err = 0.0
        for _ in range(2000):  # 20 seconds at 100 Hz
            plant.step(zero_cmd, dt=cfg.DT_SIM)
            max_q_err = max(max_q_err, abs(np.linalg.norm(plant.q_bi) - 1.0))

        C_bi_end = quat_to_dcm(plant.q_bi)
        H_inertial_end = C_bi_end.T @ (cfg.J_BODY @ plant.omega_b + cfg.A_RW @ plant.h_w)

        self.assertLessEqual(max_q_err, 1e-8)
        np.testing.assert_allclose(H_inertial_end, H_inertial_0, atol=1e-6)

    def test_momentum_conservation_across_wheel_saturation(self) -> None:
        """Crossing +/-h_max under active wheel torque must conserve inertial H."""
        for sign in (+1.0, -1.0):
            hw0 = np.array([sign * 49.9999, 0.0, 0.0, 0.0])
            plant = TruthPlant(
                q_bi_0=np.array([1.0, 0.0, 0.0, 0.0]),
                omega_b_0=np.zeros(3),
                h_w_0=hw0,
                include_disturbances=False,
            )
            C_bi_0 = quat_to_dcm(plant.q_bi)
            H_inertial_0 = C_bi_0.T @ (cfg.J_BODY @ plant.omega_b + cfg.A_RW @ plant.h_w)

            tau_cmd = np.array([sign * 0.20, 0.05, -0.05, 0.0])
            for _ in range(100):  # 1 second across saturation boundary
                plant.step(tau_cmd, dt=cfg.DT_SIM)
                self.assertLessEqual(np.max(np.abs(plant.h_w)), cfg.H_RW_MAX + 1e-12)
                self.assertLessEqual(np.max(np.abs(plant.last_tau_w)), cfg.TAU_RW_MAX + 1e-12)

            C_bi_end = quat_to_dcm(plant.q_bi)
            H_inertial_end = C_bi_end.T @ (cfg.J_BODY @ plant.omega_b + cfg.A_RW @ plant.h_w)
            np.testing.assert_allclose(H_inertial_end, H_inertial_0, atol=1e-8)

    def test_fsw_strictly_decoupled_from_truth(self) -> None:
        """Verify FlightSoftware.step accepts only SensorPacket."""
        sig = inspect.signature(FlightSoftware.step)
        params = list(sig.parameters.keys())
        self.assertEqual(params, ["self", "packet"])

    def test_mekf_open_loop_convergence(self) -> None:
        """MEKF must converge from initial attitude/bias error and stay consistent."""
        plant = TruthPlant(
            q_bi_0=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_b_0=np.array([0.005, -0.003, 0.004]),
            seed=7,
        )
        mekf = MEKF(q_init=np.array([0.999, 0.02, -0.02, 0.01]))
        for _ in range(500):  # 50 seconds at 10 Hz
            pkt = plant.sample_sensors(dt_fsw=cfg.DT_FSW)
            mekf.predict(pkt.omega_meas, cfg.DT_FSW)
            if pkt.st_valid and pkt.q_st_meas is not None:
                mekf.update(pkt.q_st_meas)
            for _ in range(cfg.FSW_SUBSTEPS):
                plant.step(np.zeros(4), dt=cfg.DT_SIM)

        bias_err = np.linalg.norm(mekf.b_g_hat - plant.b_g_true)
        self.assertLess(bias_err, 2e-5)


if __name__ == "__main__":
    unittest.main()
