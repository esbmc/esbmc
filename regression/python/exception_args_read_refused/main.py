# The model keeps only the message, so a raised exception's args, which
# need not come from one string, are not read.
try:
    raise ValueError("bad")
except ValueError as e:
    assert e.args[0] == "bad"
