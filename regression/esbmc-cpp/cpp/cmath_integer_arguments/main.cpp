#include <cassert>
#include <cmath>
#include <type_traits>

int main()
{
  int n = 9;
  assert(std::floor(n) == 9.0 && std::fabs(-n) == 9.0);
  assert(std::pow(n, 2) == 81.0);
  assert(std::fmod(n, 4) == 1.0 && std::fmax(n, 9.5f) == 9.5);
  assert(std::lround(n) == 9 && std::scalbn(n, 1) == 18.0);

  static_assert(std::is_same<decltype(std::sqrt(n)), double>::value, "");
  static_assert(std::is_same<decltype(std::fmod(1.f, 2)), double>::value, "");
  static_assert(std::is_same<decltype(std::fmod(1.f, 1.f)), float>::value, "");
  static_assert(
    std::is_same<decltype(std::fmod(1.L, 2)), long double>::value, "");
  return 0;
}
