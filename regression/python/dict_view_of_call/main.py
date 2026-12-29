def f() -> dict[str, int]:
    return {"a": 1, "b": 2}


n = 0
for k in f().keys():
    assert k == "a" or k == "b"
    n += 1
assert n == 2

total = 0
for v in f().values():
    total += v
assert total == 3

ks = [k for k in f().keys()]
assert len(ks) == 2
