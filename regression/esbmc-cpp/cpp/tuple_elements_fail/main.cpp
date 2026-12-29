#include <cassert>
#include <tuple>

int nondet_int();

typedef std::tuple<int, long, int, char, int, long, int, int> T8;

int main()
{
  int a = nondet_int(), b = nondet_int();
  T8 x(1, 2, 3, 'c', 5, 6, 7, a), y(1, 2, 3, 'c', 5, 6, 7, b);
  // Wrong when the last elements are equal.
  assert(x < y || y < x);
}
