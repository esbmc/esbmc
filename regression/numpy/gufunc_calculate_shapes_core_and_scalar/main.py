def _calculate_shapes(broadcast_shape, dim_sizes, list_of_core_dims):
    """Helper for calculating broadcast shapes with core dimensions."""
    return [
        broadcast_shape + tuple(dim_sizes[dim] for dim in core_dims)
        for core_dims in list_of_core_dims
    ]


# vectorize(signature="(n),()->()"): one core dimension, then none.
assert _calculate_shapes((4, ), {"n": 3}, [("n", ), ()]) == [(4, 3), (4, )]
