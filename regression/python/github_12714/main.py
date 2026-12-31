try:
    x = float("0x1p3")
    assert False
except ValueError:
    pass

s = "nan(1)"
try:
    x = float(s)
    assert False
except ValueError:
    pass

try:
    x = int("010", 0)
    assert False
except ValueError:
    pass

t = "010"
try:
    x = int(t, 0)
    assert False
except ValueError:
    pass

assert int("00", 0) == 0 and int("0_0", 0) == 0
assert int("0x1F", 0) == 31 and int("010") == 10
assert float("1_0.5") == 10.5
