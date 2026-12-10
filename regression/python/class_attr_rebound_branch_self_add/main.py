class C:
    v = 0


a = C()
C.v = 2
if nondet_bool():
    a.v = a.v + 3
assert a.v == 2 or a.v == 5
