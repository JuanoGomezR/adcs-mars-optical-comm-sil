"""Discrete Flight Software (FSW) module running at 10 Hz.

Strictly blind to true spacecraft states: consumes only SensorPacket and
outputs ActuatorCommand. Synchronizes predict/update on t=0 initialization.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

import config as cfg
from environment_plant import SensorPacket
from guidance_control import GuidanceAndControl
from mekf import MEKF


@dataclass(frozen=True)
class ActuatorCommand:
    """Discrete FSW output packet."""
    t: float
    tau_w_cmd: np.ndarray
    q_hat: np.ndarray
    b_g_hat: np.ndarray
    std_3sigma: np.ndarray
    q_ref: np.ndarray
    los_I: np.ndarray


class FlightSoftware:
    """Decoupled onboard ADCS software (MEKF + Guidance + Quaternion Controller)."""

    def __init__(
        self,
        q_init_est: np.ndarray,
        b_g_init_est: Optional[np.ndarray] = None,
        dt_fsw: float = cfg.DT_FSW,
    ) -> None:
        self.dt_fsw = dt_fsw
        self.mekf = MEKF(q_init=q_init_est, b_g_init=b_g_init_est)
        self.gc = GuidanceAndControl(dt_fsw=dt_fsw)
        self.omega_meas_prev: Optional[np.ndarray] = None

    def step(self, packet: SensorPacket) -> ActuatorCommand:
        """Execute one discrete FSW cycle from a corrupted SensorPacket."""
        # Skip prediction on the initial t=0 packet; propagate from t_{k-1} to t_k thereafter
        if self.omega_meas_prev is not None:
            self.mekf.predict(self.omega_meas_prev, self.dt_fsw)
        self.omega_meas_prev = packet.omega_meas.copy()

        if packet.st_valid and packet.q_st_meas is not None:
            self.mekf.update(packet.q_st_meas)

        omega_hat = packet.omega_meas - self.mekf.b_g_hat

        tau_w_cmd, q_ref, los_I = self.gc.compute_wheel_torque(
            q_hat=self.mekf.q_hat,
            omega_hat=omega_hat,
            h_w_meas=packet.h_w_meas,
            r_sc_I=packet.r_sc_I,
            v_sc_I=packet.v_sc_I,
            r_geo_I=packet.r_geo_I,
            v_geo_I=packet.v_geo_I,
        )

        return ActuatorCommand(
            t=packet.t,
            tau_w_cmd=tau_w_cmd,
            q_hat=self.mekf.q_hat.copy(),
            b_g_hat=self.mekf.b_g_hat.copy(),
            std_3sigma=self.mekf.get_std_3sigma(),
            q_ref=q_ref,
            los_I=los_I,
        )
