def _calculate_shapes(broadcast_shape, dim_sizes, list_of_core_dims):
    """Helper for calculating broadcast shapes with core dimensions."""
    return [
        broadcast_shape + tuple(dim_sizes[dim] for dim in core_dims)
        for core_dims in list_of_core_dims
    ]


shapes = _calculate_shapes((5, ), {"m": 2, "n": 3}, [("m", "n"), ("n", ), ()])
assert shapes == [(5, 2, 3), (5, 3), (5, )]
