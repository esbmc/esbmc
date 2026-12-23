# An int or a bool stored in a dict[K, float] was read as the bits of a double.
def read(d: dict[str, float]) -> float:
    return d["a"]


prices: dict[str, float] = {"a": 4, "b": 5}
assert prices["a"] == 4
assert prices["b"] / 2 == 2.5
assert prices.get("a") == 4
assert prices.get("a", 0.5) == 4
assert prices.get("c", 0.5) == 0.5
assert prices.setdefault("a", 0.5) == 4
assert read(prices) == 4
assert read({"a": -3}) == -3

prices["b"] = 7
assert prices["b"] == 7
prices["b"] += 0.5
assert prices["b"] == 7.5
prices["b"] = True
assert prices["b"] == 1
prices["b"] = 2.5
assert prices["b"] == 2.5


assert prices.pop("a") == 4
assert prices.pop("a", 0.5) == 0.5
