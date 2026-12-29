d = {'a': [1, 2]}
x = d.get('a')
assert x == [1, 2]

groups = {}
groups.setdefault('b', []).append(3)
groups.setdefault('b', []).append(4)
assert groups['b'] == [3, 4]
assert groups.pop('b') == [3, 4]
