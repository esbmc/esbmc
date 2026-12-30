items = [1, 2]
seen = 0
later = (x for x in items)
for item in later:
    seen += item
    if item == 1:
        items.append(4)
assert seen == 3
