# #13719: original *= 2 changes the list same_list shares.
original = [1]
same_list = original
original *= 2
assert len(same_list) != 2
