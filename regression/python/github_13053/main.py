a = b = {}
a["x"] = 1
assert b["x"] == 1

c = d = {"k": 1}
d["k"] = 5
assert c["k"] == 5
