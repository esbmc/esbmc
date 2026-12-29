# #10130: a stored and/or of an empty str and a bool is false.
t = ""
r = t and t[0] == "a"
assert r
