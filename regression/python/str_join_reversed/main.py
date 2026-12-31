res = ['A', 'B']
assert ''.join(reversed(res)) == 'BA'
assert ''.join(sorted(['b', 'a'])) == 'ab'
assert '-'.join(list(res)) == 'A-B'
