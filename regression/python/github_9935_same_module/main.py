import pkg.sub

m = pkg if nondet_bool() else pkg
assert m.f() == 1
