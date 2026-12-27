# #8965: a user value generator with int and bool keys, and a bound.
def flag():
    return nondet_bool()


d = nondet_dict(2, nondet_int, flag)
assert len(d) <= 2
assert len(d) == 0 or 0 in d
e = nondet_dict(key_type=nondet_bool(), value_type=flag)
assert len(e) <= 2
assert len(e) == 0 or True in e
