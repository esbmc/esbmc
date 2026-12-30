numbers = {1}
assert numbers.add(2) is None
assert numbers.discard(1) is None
assert numbers.update([3]) is None
assert numbers == {2, 3}

table = {1: 2}
assert table.update({3: 4}) is None
assert len(table) == 2
assert table.clear() is None
assert len(table) == 0

seen = set()
unique = [n for n in [1, 1, 2] if not (n in seen or seen.add(n))]
assert unique == [1, 2]
