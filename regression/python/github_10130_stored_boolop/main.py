# #10130: a stored and/or of a str and a bool keeps an empty str false.
t = ""
r = t and t[0] == "a"
assert not r
u = "ab"
s = u and u[0] == "a"
assert s
