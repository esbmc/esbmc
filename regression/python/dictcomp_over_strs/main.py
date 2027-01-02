seen = {"a": 1}
counts = {k: seen.get(k, 0) + 1 for k in ["a", "bc"]}
assert counts["a"] == 2
assert counts["bc"] == 1
assert len({c: 1 for c in "aba"}) == 2


def flags(names: list[str]) -> dict[str, bool]:
    return {n: n in seen for n in names}


found = flags(["a", "d"])
assert found["a"] and not found["d"]
