d = {"a": {"b": 3}}
x = d["a"]["b"]
assert x == 3

e = {1: {2: 3.5}, 4: {5: 6.5}}
y = e[4][5]
assert y == 6.5

f = {"a": {"b": {"c": 7}}}
z = f["a"]["b"]["c"]
assert z == 7
w = f["a"]["b"]
assert w["c"] == 7


def get(g: dict[str, dict[str, int]]) -> int:
    v = g["p"]["q"]
    return v


assert get({"p": {"q": 4}}) == 4
