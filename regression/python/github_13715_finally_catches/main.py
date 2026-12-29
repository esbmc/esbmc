# #13715: an exception caught inside the finally does not replace the one it re-raises.
cleaned = False
caught = False
try:
    try:
        raise ValueError
    except ValueError:
        raise KeyError
    finally:
        try:
            raise IndexError
        except IndexError:
            cleaned = True
except KeyError:
    caught = True

assert cleaned
assert caught
