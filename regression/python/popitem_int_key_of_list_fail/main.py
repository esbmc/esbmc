def last_key() -> int:
    groups = {3: [7], 4: [8, 9]}
    key, members = groups.popitem()
    assert len(members) == 2
    return key


places = {1: (5, 6), 2: (7, 8)}
places[9] = (0, 1)
key, place = places.popitem()
assert key == 9 and place[1] == 1
assert places.popitem()[0] == 2
assert last_key() == 3
