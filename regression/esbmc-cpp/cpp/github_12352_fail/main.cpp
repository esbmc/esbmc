#include <algorithm>
#include <cassert>
constexpr int MAX_VAL{std::max(3, 7)};
int main()
{
  static_assert(MAX_VAL == 7, "std::max is constexpr since C++14");
  assert(std::min(MAX_VAL, 9) == 9);
  return 0;
}
