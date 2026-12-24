# A tuple element is read before a later element's walrus binds it (#12771).
def pair() -> tuple[int, int]:
    k = 1
    return k, (k := 5)


assert pair() == (5, 5)
