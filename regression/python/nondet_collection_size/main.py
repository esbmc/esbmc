# --nondet-collection-size bounds a nondet_list() that gives no size (#11323).
x = nondet_list()
assert len(x) <= 3
