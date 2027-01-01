def order_after(n, source, destination):
    order = [i for i in range(n) if i not in source]
    for dest, src in sorted(zip(destination, source)):
        order.insert(dest, src)
    return order


assert order_after(3, [0], [2]) == [1, 2, 0]
assert order_after(3, [2, 0], [0, 1]) == [2, 0, 1]
