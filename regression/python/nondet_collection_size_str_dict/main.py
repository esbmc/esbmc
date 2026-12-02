# A str-keyed dict stays capped at the 8 keys of the model table.
d = nondet_dict(key_type=nondet_str())
assert len(d) <= 8
e = nondet_dict(key_type=nondet_str())
assert len(e) <= 8
