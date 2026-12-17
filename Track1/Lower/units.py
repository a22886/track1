"""Only the documented v2 joint conventions are used at this boundary."""

import numpy as np
from ..RestoreKit.motor import DEGREES

# v2 SINGLE_LIMITS_DEG with the actual gripper bus floor of zero.
# Keep the wrapper self contained, without importing console internals.
LIMIT = np.array(
    [[-110, 110], [-100, 100], [-97, 97], [-95, 95], [-158, 163], [0, 100]], float
)
NATIVE = np.array([[-100, 100]] * 5 + [[0, 100]], float)

# robot_console.TASKS["lift"].homes["right_arm"][3], RESET_TOLERANCE[3]
# and HOME_TOLERANCE[3].
# The v2 Lift loop checks home, but does not pass its calibration to the policy.
LIFT_WRIST_HOME = 71.62
RESET_TOLERANCE = 3.0
HOME_TOLERANCE = 12.0


class Units:
    def __init__(self, sides, normalized, scales, task, initial):
        self.factors = []
        self.limits = [None, None]
        self.bounds = []
        for side in sides:
            arm = int(side == "right_arm")
            if normalized:
                scale = scales.get(side)
                if scale is None:
                    # Native Lift. No simulated spans or assumed device JSON.
                    factor = np.ones(6)
                    limits = NATIVE.copy()
                    if task == "lift" and initial[3] > 0:
                        # Express the wrist motion relative to the observed
                        # starting wrist. Leave the normal reset band alone.
                        # This is a pose reference, not a measured device scale.
                        wrist = float(initial[3])
                        model_home = np.clip(
                            wrist * DEGREES[arm, 3],
                            LIFT_WRIST_HOME - RESET_TOLERANCE,
                            LIFT_WRIST_HOME + RESET_TOLERANCE,
                        )
                        factor[3] = wrist * DEGREES[arm, 3] / model_home
                        # At the accepted home, scale * wrist <= 83.62 deg.
                        # Avoid requesting an unreachable overhead wrist pose
                        # even at this upper bound. Keep actual v2 limits intact.
                        limits[3, 1] = min(
                            100.0,
                            wrist * LIMIT[3, 1] / (LIFT_WRIST_HOME + HOME_TOLERANCE),
                        )
                else:
                    factor = DEGREES[arm] / scale
                    limits = LIMIT / scale[:, None]
                limits[:, 0] = np.maximum(limits[:, 0], NATIVE[:, 0])
                limits[:, 1] = np.minimum(limits[:, 1], NATIVE[:, 1])
            else:
                factor = DEGREES[arm]
                limits = LIMIT.copy()
            # Round floating-point targets inside the console limits.
            limits[:5] += np.array([1.0e-4, -1.0e-4])
            self.limits[arm] = (limits / factor[:, None]).T
            self.bounds.append(limits)
            self.factors.append(factor)
        self.factor = np.concatenate(self.factors)
        self.lo, self.hi = np.concatenate(self.bounds).T

    def decode(self, measured):
        return (measured / self.factor).astype(np.float32)

    def encode(self, target):
        return np.clip(target * self.factor, self.lo, self.hi).astype(np.float32)
