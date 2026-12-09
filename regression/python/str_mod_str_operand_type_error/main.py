import random

for fmt in range(4):
    try:
        if fmt == 0:
            s = "%d" % "a"
        elif fmt == 1:
            s = "%x" % "a"
        elif fmt == 2:
            s = "%f" % "a"
        else:
            s = "%c" % "ab"
        assert False
    except TypeError:
        pass

if random.random() < 0.5:
    s = "%d and %c" % (3, "z")
    assert s == "3 and z"
