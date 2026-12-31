def check(n: int, x: float) -> None:
    s = ""
    try:
        raise ValueError("a", "b")
    except ValueError as e:
        s = str(e)
    assert s == "('a', 'b')"
    try:
        raise KeyError("k", 1)
    except KeyError as e:
        s = str(e)
    assert s == "('k', 1)"
    try:
        raise ValueError(5)
    except ValueError as e:
        s = str(e)
    assert s == "5"
    try:
        raise TypeError(True)
    except TypeError as e:
        s = str(e)
    assert s == "True"
    try:
        raise ValueError(n)
    except ValueError as e:
        s = str(e)
    assert s == "7"
    try:
        raise ValueError(x)
    except ValueError as e:
        s = str(e)
    assert s == "1.5"


check(7, 1.5)
