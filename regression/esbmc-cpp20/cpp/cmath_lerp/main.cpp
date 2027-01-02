#include <cassert>
#include <cmath>
#include <type_traits>

static_assert(std::lerp(2.0, 4.0, 0.5) == 3.0);
static_assert(std::is_same_v<decltype(std::lerp(1.0f, 2.0f, 3.0f)), float>);
static_assert(std::is_same_v<decltype(std::lerp(1.0f, 2.0f, 3)), double>);

float nondet_float();

int main()
{
  assert(std::lerp(-1.0, 1.0, 0.5) == 0.0);
  assert(std::lerp(2.0f, 4.0f, 2.0f) == 6.0f);
  assert(std::lerp(1, 3, 0.5L) == 2.0L);

  float end = nondet_float();
  __ESBMC_assume(std::isfinite(end));
  assert(std::lerp(2.0f, end, 1.0f) == end);
}
