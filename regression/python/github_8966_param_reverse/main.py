def f(data):
    return sorted(data, key=lambda x: x["c"], reverse=True)


s = f([{"c": 1}, {"c": 2}])
assert s[0]["c"] == 2
