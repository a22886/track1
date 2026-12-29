"""Only the documented v2 joint conventions are used at this boundary."""

import numpy as np
from ..RestoreKit.motor import DEGREES

# v2 SINGLE_LIMITS_DEG with the actual gripper bus floor of zero.
# Keep the wrapper self contained, without importing console internals.
LIMIT = np.array(
    [[-110, 110], [-100, 100], [-97, 97], [-95, 95], [-158, 163], [0, 100]], float
)
NATIVE = np.array([[-100, 100]] * 5 + [[0, 100]], float)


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
