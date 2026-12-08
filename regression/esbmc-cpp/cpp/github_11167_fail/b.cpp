#include <type_traits>

template <typename T, std::enable_if_t<std::is_signed<T>::value, int> = 0>
T g(T v)
{
  return v;
}

template <typename T, std::enable_if_t<std::is_unsigned<T>::value, long> = 0>
T g(T v)
{
  return v + 1;
}

int use(int v)
{
  return g(v) + static_cast<int>(g(static_cast<unsigned>(v)));
}
