try:
    raise ValueError("a", "b")
except ValueError as e:
    assert str(e) == "a"
