#pragma once

#include <string>
#include <vector>

/// Validates a shape vector on its own, ahead of building the backing
/// buffer (e.g. for `np.zeros`/`np.ones`/`np.full` call sites). Throws
/// std::runtime_error with a NumPy-compatible ValueError message when a
/// dimension is negative or the element count overflows.
void validate_ndarray_shape(const std::vector<long long> &shape);

/// Row-major element strides of a contiguous array of `shape`.
std::vector<long long> contiguous_strides(const std::vector<long long> &shape);

/// A shape as NumPy spells it in a message: `(2,)`, `(2,3)`.
std::string shape_text(const std::vector<long long> &shape);
