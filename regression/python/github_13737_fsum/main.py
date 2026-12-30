# math.fsum rounds the exact sum once, so no partial sum is lost.
import math

assert math.fsum([1e100, 1.0, -1e100]) == 1.0

# 1 + 2**-53 is a tie that rounds to 1; 2**-106 breaks it away from zero.
assert math.fsum([1.0, 1.1102230246251565e-16]) == 1.0
assert math.fsum([1.0, 1.1102230246251565e-16, 1.232595164407831e-32]) > 1.0
assert math.fsum([-1.0, -1.1102230246251565e-16, -1.232595164407831e-32]) < -1.0

# The smaller partial sum has the other sign, or there is no tie to break.
assert math.fsum([1.0, 1.0, -1.1102230246251565e-16]) == 2.0
assert math.fsum([-1.0, -1.0, 1.1102230246251565e-16]) == -2.0
assert math.fsum([6.842277657836021e-49, -1.0, -5.551115123125783e-17,
                  -1.1102230246251565e-16]) == -1.0000000000000002

assert math.copysign(1.0, math.fsum([-0.0])) == 1.0
assert math.copysign(1.0, math.fsum([-0.0, -0.0, -0.0])) == 1.0
