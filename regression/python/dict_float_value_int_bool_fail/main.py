prices: dict[str, float] = {"a": 1.5}
prices["a"] = 3 > 2
assert prices["a"] != 1
