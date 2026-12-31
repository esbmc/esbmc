# #13715: finally runs when an except handler raises, then the new exception propagates.
cleaned = False
caught = False
try:
    try:
        raise ValueError
    except ValueError:
        raise KeyError
    finally:
        cleaned = True
except KeyError:
    caught = True

assert cleaned
assert caught
