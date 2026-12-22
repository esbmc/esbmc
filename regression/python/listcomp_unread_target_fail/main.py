def ones(l):
    return [1 for c in l]


assert len(ones([(), (1,)])) == 3
