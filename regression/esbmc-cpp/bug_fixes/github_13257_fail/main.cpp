// #13257: repeated assignment of a nested std::tuple must not make the
// constant propagation check walk the shared updates as a tree. The copied
// head is 1, so the assertion fails.
#include <cassert>
#include <tuple>
extern int nondet_int();

#define A4                                                                     \
  y = x;                                                                       \
  y = x;                                                                       \
  y = x;                                                                       \
  y = x;

int main()
{
  int a = nondet_int();
  std::tuple<int, int, int, int, int, int, int, int> x(1, 2, 3, 4, 5, 6, 7, a),
    y(0, 0, 0, 0, 0, 0, 0, 0);
  A4 A4 A4 A4 A4 A4 A4 A4
  assert(std::get<0>(y) == 0);
}
