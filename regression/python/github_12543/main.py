# #12543: an exception built from literals that are not one string reads back its args.
e = Exception(1)
assert e.args[0] == 1

v = ValueError("bad", 2)
assert len(v.args) == 2
assert v.args == ("bad", 2)

n = Exception(-1)
assert n.args[0] < 0

k = KeyError()
assert len(k.args) == 0
