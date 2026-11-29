# Only this second file on the command line imports math: its ulp, and
# what ulp calls, are converted although the entry file never names them.
import math

assert math.ulp(8.0) == 2.220446049250313e-16
