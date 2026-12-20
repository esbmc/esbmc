# A size given in the call wins over --nondet-collection-size.
x = nondet_list(5)
assert len(x) <= 4
