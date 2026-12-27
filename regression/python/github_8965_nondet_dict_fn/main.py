# #8965: nondet_dict calls a user value generator once per entry.
def small():
    return nondet_int() % 10


d = nondet_dict(nondet_str, small)
for v in d.values():
    assert -10 < v < 10
