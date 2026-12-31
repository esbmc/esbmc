def raises(kind: int) -> bool:
    try:
        if kind == 0:
            "{:q}".format(5)
        elif kind == 1:
            "{:d}".format(1.5)
        else:
            "{:d}".format("a")
    except ValueError:
        return True
    return False


assert raises(0) and raises(1) and raises(2)
assert "{:d} {:x} {:>3}".format(5, 255, "a") == "5 ff   a"
