def keep(d: dict[int, int]) -> dict[int, int]:
    d = {k: v for k, v in d.items()}
    return d


assert len(keep({1: 2, 3: 4})) == 0
