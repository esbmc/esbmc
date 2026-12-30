#include <cassert>
#include <tuple>

int nondet_int();

constexpr std::tuple<int, int, int> a(1, 2, 3), b(1, 2, 3), c(1, 3, 0);
static_assert(a == b, "");
static_assert(a != c, "");
static_assert(a < c, "");
static_assert(!(c < a), "");
static_assert(!(a < b), "");

int main()
{
  int i = nondet_int(), j = nondet_int();
  std::tuple<int, int> x(1, i), y(1, j);
  assert((x < y) == (i <= j));
  assert((x == y) == (i == j));
}
