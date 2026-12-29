"""Course layout in millimetres. These are reference dimensions, not motor calibration.

All XY coordinates use the registered tabletop. v2 supplies no block size,
base transforms or target zone annotations. Update these only from measurements.
The Sort latent model itself always uses its training coordinate system.
"""

BLOCK_MM = 30.0
LEFT_BASE_Y_MM = 300.0
PAN_X_MM = 38.8353
SORT_GOALS = (("G", 0, (204.0, 385.0)), ("R", 1, (204.0, 9.0)))


def pan_origin(arm):
    return PAN_X_MM / 1000, LEFT_BASE_Y_MM * (1 - arm) / 1000
