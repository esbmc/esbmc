values = [1]
flag = True
if flag:
    later = (v for v in values)
values.append(5)
assert sum(later) == 6
