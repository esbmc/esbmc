#include <cassert>
#include <compare>
#include <tuple>

int nondet_int();
double nondet_double();

int main()
{
  int a = nondet_int();
  double d = nondet_double();
  std::tuple<double, int> u(d, a), v(d, a);
  // Wrong when d is a NaN.
  assert((u <=> v) == 0);
}
