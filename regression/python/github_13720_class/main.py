class Refused(ValueError):
    pass


assert issubclass(ValueError, Exception)
assert issubclass(KeyError, (int, LookupError))
assert issubclass(Refused, BaseException)
assert not issubclass(KeyError, ValueError)
assert not issubclass(Exception, ValueError)
assert not isinstance(5, bytes)
assert not isinstance(True, bytes)
assert not isinstance(2.5, bytes)
assert isinstance(b"a", bytes)
assert isinstance(b"", (int, bytes))
