"""What was measured on the real V3 Pro (logs of 2026-12-28, motors on 24 V).

Every number the training takes from the robot is in this file. Where each one comes
from, and how sure it is, is in docs/v3_pro_real_params.md.
"""

# PD gains. The robot must run the same pair.
KP = 25.0
KD = 0.5

# Motor. Full torque up to CORNER_SPEED, then a straight line down to zero at
# NO_LOAD_SPEED. Braking keeps full torque.
EFFORT_LIMIT = 27.0  # Nm
CORNER_SPEED = 3.5  # rad/s
NO_LOAD_SPEED = 5.2  # rad/s
SATURATION_EFFORT = EFFORT_LIMIT * NO_LOAD_SPEED / (NO_LOAD_SPEED - CORNER_SPEED)

# Joints.
ARMATURE = {"hip": 0.040, "thigh": 0.037, "calf": 0.048}  # kg m^2
FRICTION = {"hip": 0.41, "thigh": 0.26, "calf": 1.70}  # Nm
DAMPING = 0.10  # Nm s/rad, of the joint itself; not KD

# Total time from reading the state to torque at the joint, IMU included. It is put on
# the motor command only: adding an observation delay as well would count it twice.
DELAY_S = (0.005, 0.025)

# Randomization, one draw per robot unless noted.
OUTPUT_RANGE = (0.70, 1.05)  # share of the torque the PD law asks for that arrives
OUTPUT_ROBOT_RANGE = (0.75, 1.00)  # part of it shared by all 12 joints
OUTPUT_JOINT_RANGE = (0.70 / 0.75, 1.05)  # part drawn per joint
TRUNK_MASS_RANGE = (-0.5, 2.5)  # kg added
TRUNK_COM_RANGE = {0: (-0.03, 0.02), 1: (-0.03, 0.03), 2: (-0.02, 0.02)}  # m added
FRICTION_SCALE_RANGE = (0.5, 1.3)  # per joint
ARMATURE_SCALE_RANGE = (0.7, 1.3)  # per joint
HIP_THIGH_BIAS_RANGE = (-0.03, 0.03)  # rad, per joint
CALF_BIAS_RANGE = (-0.03, 0.12)  # rad, per joint; the present zero is off, all one way
FOOT_FRICTION_RANGE = (0.4, 1.2)  # not measured, a wide guess
