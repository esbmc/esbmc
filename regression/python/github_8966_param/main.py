def f(data):
    return sorted(data, key=lambda x: x["c"])


s = f([{"c": 2}, {"c": 1}])
assert s[0]["c"] == 1
