def nondet_bool() -> bool: ...


numeric: bool = nondet_bool()

if numeric:
    v = float("inf")
else:
    v = "7"
overflow = False
try:
    n = int(v)
except OverflowError:
    overflow = True
assert overflow == numeric

if numeric:
    w = float("nan")
else:
    w = "8"
invalid = False
try:
    m = int(w)
except ValueError:
    invalid = True
assert invalid == numeric
