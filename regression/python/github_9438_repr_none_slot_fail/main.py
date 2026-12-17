# github issue 9438: a None-typed list slot later given 0.0 is not None
m = [None]
m[0] = 0.0
assert repr(m[0]) == "None"
