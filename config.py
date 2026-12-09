"""Frozen Stage-1 physical, orbital, actuator, sensor, and SIL configuration.

References:
- Approved Proposal: Nonlinear Attitude Control and Estimation for Deep-Space Optical Communications (2026)
- Wertz et al., Space Mission Engineering: The New SMAD
- Markley & Crassidis, Fundamentals of Spacecraft Attitude Determination and Control (2014)
- NASA Mars Fact Sheet (mu_Mars, R_Mars)
"""

import numpy as np

# ---------------------------------------------------------------------------
# 1. Simulation & SIL Rates
# ---------------------------------------------------------------------------
DT_SIM = 0.01          # Truth plant RK4 integration step [s] (100 Hz)
DT_FSW = 0.1           # Discrete flight software step [s] (10 Hz, within [5, 20] Hz)
DT_ST = 0.5            # Star tracker update interval [s] (2 Hz)
FSW_SUBSTEPS = int(round(DT_FSW / DT_SIM))

# ---------------------------------------------------------------------------
# 2. Mars & Orbital Geometry (MRO-inspired Mars Orbiter -> GEO-A)
# ---------------------------------------------------------------------------
MU_MARS = 4.282837e13  # Mars gravitational parameter [m^3/s^2]
R_MARS = 3389.5e3      # Mars mean radius [m]
C_LIGHT = 2.99792458e8 # Speed of light [m/s]

H_PERI = 255.0e3       # Periapsis altitude [m]
H_APO = 320.0e3        # Apoapsis altitude [m]
R_PERI = R_MARS + H_PERI
R_APO = R_MARS + H_APO
SMA_MARS = 0.5 * (R_PERI + R_APO)
ECC_MARS = (R_APO - R_PERI) / (R_APO + R_PERI)
INC_MARS = np.deg2rad(92.6)  # Near-polar sun-synchronous inclination [rad]
RAAN_MARS = np.deg2rad(30.0)
ARG_P_MARS = np.deg2rad(0.0)

# Distant Earth GEO-A relay target in common inertial frame I (~1.5 AU)
R_GEO_I = np.array([2.244e11, 0.0, 0.0], dtype=float)
V_GEO_I = np.array([0.0, 24.0e3, 4.0e3], dtype=float)  # Relative Mars-Earth velocity [m/s]

# ---------------------------------------------------------------------------
# 3. Spacecraft Mass Properties & Boresight Definition
# ---------------------------------------------------------------------------
# MRO-class bus (~1000-2000 kg with deployed solar arrays & HGA)
J_BODY = np.array([
    [1250.0,  -18.0,   12.0],
    [ -18.0, 1850.0,  -25.0],
    [  12.0,  -25.0, 2100.0],
], dtype=float)
J_BODY_INV = np.linalg.inv(J_BODY)

BORESIGHT_BODY = np.array([0.0, 0.0, 1.0], dtype=float)  # +z_B optical telescope boresight
ROLL_REF_BODY = np.array([1.0, 0.0, 0.0], dtype=float)   # +x_B secondary alignment axis

# ---------------------------------------------------------------------------
# 4. Actuators: 4-Reaction Wheel Isotropic Pyramid (SMAD / NASA standard)
# ---------------------------------------------------------------------------
BETA_RW = np.arccos(1.0 / np.sqrt(3.0))  # ~54.7356 deg -> A @ A.T = (4/3) * I_3
_s, _c = np.sin(BETA_RW), np.cos(BETA_RW)
A_RW = np.array([
    [_s, -_s,  0.0,  0.0],
    [0.0, 0.0,  _s,  -_s],
    [_c,  _c,  _c,   _c],
], dtype=float)
A_RW_PINV = np.linalg.pinv(A_RW)

TAU_RW_MAX = 0.20      # Max torque per wheel [N*m]
H_RW_MAX = 50.0        # Max angular momentum per wheel [N*m*s]

# ---------------------------------------------------------------------------
# 5. Sensors (Gyroscope + Star Tracker)
# ---------------------------------------------------------------------------
GYRO_ARW = 1.5e-5      # Angle Random Walk sigma_v [rad/sqrt(s)]
GYRO_RRW = 5.0e-8      # Rate Random Walk sigma_u [rad/s^(3/2)]
GYRO_BIAS_TRUE_0 = np.array([5.0, -4.0, 3.0], dtype=float) * 1e-5  # [rad/s]

# Star Tracker 1-sigma noise [cross-boresight x, cross-boresight y, roll z] [rad]
ST_SIGMA = np.array([20.0e-6, 20.0e-6, 100.0e-6], dtype=float)

# ---------------------------------------------------------------------------
# 6. Control Gains & Mission Requirements
# ---------------------------------------------------------------------------
WN_CTRL = 0.09         # Closed-loop natural frequency [rad/s]
ZETA_CTRL = 0.90       # Damping ratio
KP_CTRL = 2.0 * (WN_CTRL ** 2) * np.diag(J_BODY)
KD_CTRL = 2.0 * ZETA_CTRL * WN_CTRL * np.diag(J_BODY)
OMEGA_SLEW_MAX = 0.005 # Max commanded slew rate [rad/s] for bounded-torque acquisitions

MAX_BORESIGHT_ERR_RAD = 5.0e-3  # 5 mrad coarse ADCS pointing requirement
PAT_FOV_REF_RAD = 5.0e-3        # Coarse PAT capture range for simplified optical loss
