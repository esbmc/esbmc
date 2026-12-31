def key_c(x):
    return x["c"]


def f(data):
    return sorted(data, key=key_c)


s = f([{"c": 2}, {"c": 1}])
assert s[0]["c"] == 1
