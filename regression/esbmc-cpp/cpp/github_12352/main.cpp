#include <algorithm>
#include <cstddef>
constexpr std::size_t MAX_SIZE{std::max(sizeof(int), sizeof(long))};
constexpr int MIN_SIZE{std::min(3, 7)};
int main()
{
  static_assert(MAX_SIZE == sizeof(long), "std::max is constexpr since C++14");
  static_assert(MIN_SIZE == 3, "std::min is constexpr since C++14");
  return 0;
}
