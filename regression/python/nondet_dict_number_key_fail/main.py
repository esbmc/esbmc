d = nondet_dict(0, key_type=nondet_int(), value_type=nondet_int())
d[1] = 5
assert 1.0 not in d
