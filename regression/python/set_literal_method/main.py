assert {1, 2}.union({3}) == {1, 2, 3}
assert {1, 2}.intersection({2, 3}) == {2}
assert {1, 2}.difference({2}) == {1}
assert {1, 2}.symmetric_difference({2, 3}) == {1, 3}
{1, 2}.add(3)
{1, 2}.discard(7)
{1, 2}.update({3})
{1, 2}.remove(1)
try:
    {1, 2}.remove(7)
    assert False
except KeyError:
    pass
[1, 2].remove(1)
try:
    [1, 2].remove(3)
    assert False
except ValueError:
    pass
