def calculate_shapes(broadcast_shape, dim_sizes, list_of_core_dims):
    return [
        broadcast_shape + tuple(dim_sizes[dim] for dim in core_dims)
        for core_dims in list_of_core_dims
    ]


def pairs():
    return [tuple([1, 2]), tuple([3])]


assert calculate_shapes((4, ), {}, [(), ()]) == [(4, ), (4, )]
shapes = calculate_shapes((4, ), {}, [(), ()])
assert shapes == [(4, ), (4, )]
assert pairs() == [(1, 2), (3, )]
assert pairs() != [(1, 2), (4, )]
assert [(1.5, 2)] == [(1.5, 2)]
