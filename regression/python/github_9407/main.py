cancel = [1e100, 1.0, -1e100]
tenths = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
huge = [1e308, 1e308]

assert sum(cancel) == 1.0
assert sum(tenths) == 1.0
assert sum(cancel, 0.5) == 1.5
assert sum(huge) == float("inf")
