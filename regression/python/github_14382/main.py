def make() -> dict:
    return {"r": 1}


def many(f) -> list:
    r = []
    r.append(f())
    return r


data = [{"r": 2}] + many(make)
last = data[1:]
assert last[0]["r"] == 1
