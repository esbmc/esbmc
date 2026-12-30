# #13730: type(e).__name__ names the class raised, so the except clause's is wrong.
name = ""
try:
    raise ValueError(5)
except Exception as error:
    name = type(error).__name__
assert name == "Exception"
