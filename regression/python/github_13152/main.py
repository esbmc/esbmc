# #13152: the copy of xs made before f() runs keeps xs's element types.
def f() -> int:
    return 2


xs = [1.5, 2.5]
ys = xs + [f()]
assert ys[0] == 1.5
assert ys[1] == 2.5
assert ys[2] == 2
assert len(ys) == 3
