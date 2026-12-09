def g(n: int) -> int:
    total = 0
    for k in range(0, 9, n):
        total = total + k
    return total


print(g(0))
