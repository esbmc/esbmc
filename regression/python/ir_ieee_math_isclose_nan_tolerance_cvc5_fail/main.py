import math

# A NaN rel_tol leaves abs_tol in force.
assert not math.isclose(1.0, 1.5, rel_tol=float("nan"), abs_tol=1.0)
