# 2 ** n with a negative n is a float; range() rejects it under --ir-ieee
def width(n: int) -> int:
    count = 0
    for mask in range(2 ** n):
        count += 1
    return count


width(-1)
