def count(l: list[tuple]) -> int:
    return len([1 for c in l])


assert count([(), ()]) == 2
