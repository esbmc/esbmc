#include <python-frontend/numpy/ndarray_shape.h>

#include <limits>
#include <stdexcept>

void validate_ndarray_shape(const std::vector<long long> &shape)
{
  for (long long dim : shape)
    if (dim < 0)
      throw std::runtime_error(
        "ValueError: negative dimensions are not allowed");

  long long product = 1;
  for (long long dim : shape)
  {
    if (dim != 0 && product > std::numeric_limits<long long>::max() / dim)
      throw std::runtime_error(
        "ValueError: array size overflows during creation");
    product *= dim;
  }
}

std::vector<long long> contiguous_strides(const std::vector<long long> &shape)
{
  std::vector<long long> strides(shape.size(), 1);
  for (std::size_t axis = shape.size(); axis-- > 1;)
    strides[axis - 1] = strides[axis] * shape[axis];
  return strides;
}

std::string shape_text(const std::vector<long long> &shape)
{
  std::string text = "(";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += std::to_string(shape[i]) +
            (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
  return text + ")";
}
