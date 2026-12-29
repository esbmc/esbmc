d = {"a": {"b": 4}}
value = d.copy()["a"]["b"]
assert value == 4
