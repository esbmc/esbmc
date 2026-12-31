# #13412: a set returned by a function compares by its elements.
def mk() -> set[int]:
    return {1, 2}


assert mk() != {1, 2}
