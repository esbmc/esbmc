# GitHub #6260: `None in <list>` searches the list for None, so it is False
# here, and `x in nums` and `x not in nums` cannot both hold.
x = None
nums = [1, 2, 3]

assert not (x in nums)
assert x not in nums
assert None in [1, None]
