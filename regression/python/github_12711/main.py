e = OSError()
assert str(e) == ""
s = "a"
try:
    raise RuntimeError()
except RuntimeError as err:
    s = str(err)
assert s == ""
assert str(FileNotFoundError()) == ""
assert str(OSError("x")) == "x"
