d = {1: 5}
e = {1: 6, 2: 7}
first: bool = False
key: int = 2

literal = {1: 5}[1]
assert literal == 5
mixed = {1: 5, 2: 2.5}[key]
assert mixed == 2.5
flag = {1: True, 2: 7}[key]
assert flag == 7
nested = {1: {2: 3}}[1][2]
assert nested == 3
built = {i: i * 2 for i in range(3)}[2]
assert built == 4
called = dict(a=5)["a"]
assert called == 5
merged = (d | e)[1]
assert merged == 6
copied = d.copy()[1]
assert copied == 5
chosen = (d if first else e)[1]
assert chosen == 6
assert (d if first else e)[1] + 1 == 7
whole = {1: 7, 2: 2.0}[1]
assert isinstance(whole, int)
if len(d) == 1:
    d = {1: "s"}
rebound = d.copy()[1]
assert rebound == "s"
