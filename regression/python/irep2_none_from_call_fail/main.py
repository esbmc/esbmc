def g() -> None:
    return None


d = {"a": 1}
v = d.get("a")
v = g()
assert v is not None
