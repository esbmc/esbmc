# Dict keys are looked up by type, so a float does not find an equal int key.
d = {1: 5}
assert 1.0 in d
assert d[1.0] == 5
