# github issue 9438: a None-typed list slot later given 0 is not None
l = [None]
l[0] = 0
assert str(l[0]) == "None"
