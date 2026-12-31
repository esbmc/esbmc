# A method that a list, tuple, dict or set display lacks raises
# AttributeError, as CPython does; a method it has still runs.
raised = 0
try:
    [1].foobar()
except AttributeError:
    raised += 1
try:
    (1, ).foobar()
except AttributeError:
    raised += 1
try:
    {1: 2}.foobar()
except AttributeError:
    raised += 1
try:
    {1}.foobar()
except AttributeError:
    raised += 1
assert raised == 4
assert [1, 2].count(1) == 1
assert (1, 2).index(2) == 1
assert {1: 2}.get(1) == 2
assert {1}.isdisjoint({2})
