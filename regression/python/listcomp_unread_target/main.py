def ones(l):
    return [1 for c in l]


def zeros(l):
    return tuple(0 for c in l)


def ones_if(l):
    return [1 for c in l if len(l) > 1]


assert len(ones([(), (1,)])) == 2
z = zeros([(), (1,)])
assert len(z) == 2 and z[0] == 0 and z[1] == 0
assert ones_if([(), (1,)]) == [1, 1]
