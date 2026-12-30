groups = {}
groups.setdefault(1, []).append(1.0)
assert groups == {1: [1.0]}
assert {'a': [1, 2]} == {'a': [1, 2]}
assert {'a': [1, 2]} != {'a': [1, 3]}
