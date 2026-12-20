x: list[str] = nondet_list(1)
if len(x) == 1:
    assert "ab" not in x[0]
