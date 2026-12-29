def mk() -> dict:
    return {"a": [1, 2], "b": 3}


d = mk()
xs: list = d["a"]
assert len(xs) == 2
