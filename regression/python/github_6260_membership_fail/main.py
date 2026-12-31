# GitHub #6260: None is an element of nums, so `x in nums` holds.
x = None
nums = [1, None, 3]

assert not (x in nums)
