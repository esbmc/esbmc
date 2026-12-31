def f(a: "int | None") -> None:
    a = 3
    assert a == 3


f(None)
