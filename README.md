# Nonlinear Attitude Control and Estimation for Deep-Space Optical Communications (SIL)

Software-in-the-Loop (SIL) ADCS simulation for an MRO-inspired Mars orbiter (`255 x 320 km`) establishing a `1550 nm` optical downlink to a terrestrial GEO relay (`GEO-A`). Implements 3D rigid-body attitude dynamics with 4-reaction-wheel actuation, light-time-corrected optical guidance, nonlinear quaternion tracking control, and a 6-state Multiplicative Extended Kalman Filter (MEKF) with strict Truth vs. Flight Software decoupling.

## Repository Structure & File Roles

| File / Folder | Owner | Role in the SIL Architecture |
| :--- | :--- | :--- |
| `config.py` | Both (Stage 1) | Freezes all physical, orbital, inertia (`J_BODY`), 4-RW pyramid (`A_RW`), sensor noise (`GYRO_ARW/RRW`, `ST_SIGMA`), and control parameters with SMAD / NASA / MRO references. |
| `math_utils.py` | Both (Stage 1) | Scalar-first quaternion algebra (`quat_mul`, `quat_conj`, `quat_normalize`), DCM conversions (`quat_to_dcm`, `dcm_to_quat`), and `SO(3)` utilities. |
| `environment_plant.py` | Nicolás (Stage 2) | **Continuous Truth Plant (100 Hz RK4):** propagates Mars 2-body orbit, 3D Euler + 4-RW dynamics, gravity-gradient/residual disturbances, actuator saturation, and generates noisy `SensorPacket`s (no true states leaked). |
| `guidance_control.py` | Nicolás (Stage 2) | Computes the light-time-corrected (*point-ahead*) reference attitude `q_ref`, reference kinematics (`omega_ref`, `alpha_ref`), and slew-rate-limited nonlinear quaternion control law mapped via `A_RW_PINV`. |
| `mekf.py` | Juan Pablo (Stage 3) | **6-state MEKF:** propagates attitude and gyro bias from IMU rates (`predict`) and performs Joseph-form multiplicative updates from intermittent 2 Hz Star Tracker measurements (`update`). |
| `flight_software.py` | Both (Stage 4) | **Discrete FSW (10 Hz):** strictly blind to true states; ingests `SensorPacket`, executes `MEKF` + `GuidanceAndControl`, and outputs zero-order-hold `ActuatorCommand`. |
| `metrics.py` | Juan Pablo (Stage 4) | Computes boresight pointing error, settling time (`<= 5 mrad`), MEKF `±3σ` consistency, simplified optical pointing loss (dB), and generates 4-panel plots. |
| `main.py` | Both (Stage 4) | Single-command reproducible runner executing Acquisition, Continuous Tracking (with 45 s Star Tracker outage), and Disturbance Rejection, exporting all outputs to `results/`. |
| `tests/test_adcs.py` | Both (Stage 4) | Unit tests verifying `||q|| = 1` (`<= 1e-8`), inertial angular momentum conservation, strict Truth/FSW decoupling, and open-loop MEKF convergence. |
| `requirements.txt` | Both | Python package dependencies (`numpy`, `matplotlib`). |
| `results/` | Auto-generated | Output figures (`case1_acquisition.png`, `case2_tracking.png`, `case3_disturbance_rejection.png`) and `metrics_summary.csv`. |

## SIL Signal-Flow Architecture

```text
+-------------------------------------------------------------------+
|                  Truth Plant (environment_plant.py)               |
|  100 Hz RK4: Mars 2-Body Orbit + Rigid-Body + 4-RW + Disturbances |
|  Generates corrupted SensorPacket (Gyro ARW/RRW + 2 Hz Star Trk)  |
+---------------------------------+---------------------------------+
                                  | SensorPacket (NO true states)
                                  v
+-------------------------------------------------------------------+
|                Discrete Flight Software (flight_software.py)      |
|  10 Hz: MEKF (mekf.py) -> Point-Ahead Guidance & Nonlinear        |
|         Quaternion Control (guidance_control.py)                  |
+---------------------------------+---------------------------------+
                                  | ActuatorCommand (tau_w_cmd, ZOH)
                                  v
                     Back to Truth Plant (100 Hz)


## Quickstart & Reproduction

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 main.py
```

Running `python3 main.py` executes all three mission scenarios (**Acquisition**, **Continuous Tracking with Star Tracker Outage**, and **Disturbance Rejection**) and exports all figures and `metrics_summary.csv` to `results/`.

## Team & Roles

- **Nicolás Sánchez** (`ID: 1007015612`): 3D truth dynamics, point-ahead orbital guidance, nonlinear quaternion controller, and reaction wheel allocation.
- **Juan Pablo Gómez** (`ID: 1005153467`): Sensor error models, 6-state MEKF estimator, covariance consistency, and SIL integration/metrics.
