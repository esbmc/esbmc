# https://github.com/esbmc/esbmc/issues/10357: a str held in a variable
# passed to a numeric conversion raises TypeError.
def fmt(c: int, x: str) -> str:
    return "%d" % x if c == 0 else "%02x" % x if c == 1 else "%f" % x


for c in range(3):
    try:
        fmt(c, "a")
        assert False
    except TypeError:
        pass

name = "n"
assert "%s=%c" % (name, "z") == "n=z"
