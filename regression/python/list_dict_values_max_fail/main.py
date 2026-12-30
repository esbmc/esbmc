rows = [{"a": 2}, {"a": 3}]
assert max(r["a"] for r in rows) != 3
