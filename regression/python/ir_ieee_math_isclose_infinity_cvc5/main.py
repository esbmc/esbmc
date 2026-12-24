import math

inf = float("inf")
assert math.isclose(inf, inf)
assert not math.isclose(inf, -inf)
assert not math.isclose(inf, 1.0)
assert not math.isclose(1.0, inf, rel_tol=0.5, abs_tol=1.0)
assert not math.isclose(float("nan"), 1.0)
assert math.isclose(0.0, -0.0)
