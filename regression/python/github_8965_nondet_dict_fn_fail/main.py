# #8965: the values come from the user generator, which may return 9.
def small():
    return nondet_int() % 10


d = nondet_dict(nondet_str, small)
for v in d.values():
    assert v < 9
