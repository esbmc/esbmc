#include <cassert>
#include <cmath>
#include <type_traits>

static_assert(std::is_same_v<decltype(std::hypot(1.0f, 2.0f, 2.0f)), float>);
static_assert(std::is_same_v<decltype(std::hypot(1.0f, 2.0f, 2)), double>);

int main()
{
  assert(std::hypot(1.0, 2.0, 2.0) == 3.0);
  assert(std::hypot(2.0f, 3.0f, 6.0f) == 7.0f);
  assert(std::hypot(1, 2, 2) == 3.0);
  assert(std::hypot(0.0L, 0.0L, 2.0L) == 2.0L);
  assert(std::hypot(0.0, 0x1p1000, 0.0) == 0x1p1000);
  assert(std::hypot(0x1p-1000, 0.0, 0.0) == 0x1p-1000);
  assert(std::isinf(std::hypot(NAN, INFINITY, 0.0)));
  assert(std::isnan(std::hypot(NAN, 1.0, 0.0)));
  assert(std::isnan(std::hypot(static_cast<long double>(NAN), 0.0L, 0.0L)));
}
