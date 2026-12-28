# #13719: s |= t, s &= t, s -= t, s ^= t and xs *= n change the shared object.
def add_admin(users: set) -> None:
    users |= {"admin"}


users = {"guest"}
add_admin(users)
assert "admin" in users

s = {1, 2, 3}
alias = s
s &= {2, 3, 4}
assert alias == {2, 3}
s -= {2}
assert alias == {3}
s ^= {3, 5}
assert alias == {5}

original = [1]
same_list = original
original *= 2
assert len(same_list) == 2
original *= 0
assert len(same_list) == 0

# A frozenset and a tuple have no in-place operators: the name is rebound.
frozen = frozenset({1})
kept = frozen
frozen |= {2}
assert 2 not in kept and 2 in frozen
items = tuple([1, 2])
before = items
items *= 2
assert len(before) == 2 and len(items) == 4
