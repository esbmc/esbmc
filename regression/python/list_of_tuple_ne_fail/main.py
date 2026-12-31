def calculate_shapes(broadcast_shape, dim_sizes, list_of_core_dims):
    return [
        broadcast_shape + tuple(dim_sizes[dim] for dim in core_dims)
        for core_dims in list_of_core_dims
    ]


shapes = calculate_shapes((4, ), {}, [(), ()])
assert shapes != [(4, ), (4, )]
