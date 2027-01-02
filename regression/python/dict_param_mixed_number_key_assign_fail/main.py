def put(d: dict) -> int:
    d[1.0] = 7
    return len(d)


assert put({1: 5}) == 2
