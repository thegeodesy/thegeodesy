"""Solid Earth station displacement, IERS Technical Note 36 (2010).

Petit & Luzum (eds), Tables 1.1, 3.1 and 7.3a,b. Pin the printed
tables separately from the working conventions in iers2010.
https://iers-conventions.obspm.fr/conventions_versions.php
"""

# Metres and dimensionless mass ratios. Use the rounding of the
# Sun/Earth ratio in the IERS DEHANTTIDEINEL test calculation.
RADIUS = 6378136.6
SUN_EARTH = 332946.0482
MOON_EARTH = 0.0123000371

# Doodson multipliers of tau, s, h, p, N', ps, followed by radial
# in/out and transverse in/out amplitudes in mm (TN 36 pp. 107-108).
# fmt: off
DIURNAL = (
    (1, -2,  0, 1,  0,  0, -0.08,  0.00, -0.01,  0.01),
    (1, -1,  0, 0, -1,  0, -0.10,  0.00,  0.00,  0.00),
    (1, -1,  0, 0,  0,  0, -0.51,  0.00, -0.02,  0.03),
    (1,  0,  0, 1,  0,  0,  0.06,  0.00,  0.00,  0.00),
    (1,  1, -3, 0,  0,  1, -0.06,  0.00,  0.00,  0.00),
    (1,  1, -2, 0,  0,  0, -1.23, -0.07,  0.06,  0.01),
    (1,  1,  0, 0, -1,  0, -0.22,  0.01,  0.01,  0.00),
    (1,  1,  0, 0,  0,  0, 12.00, -0.78, -0.67, -0.03),
    (1,  1,  0, 0,  1,  0,  1.73, -0.12, -0.10,  0.00),
    (1,  1,  1, 0,  0, -1, -0.50, -0.01,  0.03,  0.00),
    (1,  1,  2, 0,  0,  0, -0.11,  0.01,  0.01,  0.00),
)
LONG_PERIOD = (
    (0,  0,  0,  0, 1, 0,  0.47,  0.16,  0.23,  0.07),
    (0,  0,  2,  0, 0, 0, -0.20, -0.11, -0.12, -0.05),
    (0,  1,  0, -1, 0, 0, -0.11, -0.09, -0.08, -0.04),
    (0,  2,  0,  0, 0, 0, -0.13, -0.15, -0.11, -0.07),
    (0,  2,  0,  0, 1, 0, -0.05, -0.06, -0.05, -0.03),
)
# fmt: on
