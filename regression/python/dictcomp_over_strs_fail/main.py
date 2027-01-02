seen = {"a": 1}
counts = {k: seen.get(k, 0) for k in ["a", "bc"]}
assert counts["bc"] == 1
