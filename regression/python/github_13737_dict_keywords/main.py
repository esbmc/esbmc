source = {"b": 1, "c": 2}
table = dict(source, a=5, c=6)
assert len(table) == 3
assert table["a"] == 5 and table["b"] == 1 and table["c"] == 6
assert len(source) == 2 and source["c"] == 2

pairs = dict([("b", 1)], a=5)
assert len(pairs) == 2 and pairs["a"] == 5 and pairs["b"] == 1
