# #13730: type(e) of a caught exception is the class raised, not the except clause's.
class AppError(Exception):
    pass


class ParseError(AppError):
    pass


name = ""
try:
    raise ValueError(5)
except Exception as error:
    name = type(error).__name__
assert name == "ValueError"

try:
    raise ParseError("bad")
except Exception as error:
    assert type(error).__name__ == "ParseError"
    assert type(error) is ParseError
