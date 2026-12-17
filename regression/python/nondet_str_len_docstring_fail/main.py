"""Length of a nondet str — sliced and whole."""
s: str = nondet_str()
if len(s) <= 2:
    assert len(s[:]) != len(s)
