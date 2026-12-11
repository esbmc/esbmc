class C:
    v = 0


class D(C):
    pass


C.v = 2
a = D()
if nondet_bool():
    a.v = 5
assert a.v == 2 or a.v == 5
