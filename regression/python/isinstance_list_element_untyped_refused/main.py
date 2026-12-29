def flatten(arr):
    for x in arr:
        if isinstance(x, list):
            for y in flatten(x):
                yield y
        else:
            yield x


assert len(list(flatten(list(flatten([[[1, 2]]]))))) == 2
