#include <cassert>
#include <compare>
#include <tuple>

int nondet_int();
double nondet_double();

struct Loud
{
  int v;
  int *log;
};
std::weak_ordering operator<=>(const Loud &a, const Loud &b)
{
  ++*a.log;
  return a.v <=> b.v;
}

typedef std::tuple<int, long, int, char, int, long, int, int> T8;
static_assert(
  (T8(1, 2, 3, 'c', 5, 6, 7, 8) <=> T8(1, 2, 3, 'c', 5, 6, 7, 9)) < 0);

int main()
{
  std::tuple<> e1, e2;
  assert((e1 <=> e2) == 0);

  int a = nondet_int(), b = nondet_int();
  T8 x(1, 2, 3, 'c', 5, 6, 7, a), y(1, 2, 3, 'c', 5, 6, 7, b);
  assert((x <=> y) == (a <=> b));

  // An element is compared only when all earlier ones are equal.
  int log = 0;
  std::tuple<int, Loud> p(a, Loud{1, &log}), q(b, Loud{2, &log});
  auto c = p <=> q;
  static_assert(std::is_same<decltype(c), std::weak_ordering>::value);
  assert((c < 0) == (a <= b));
  assert(log == (a == b ? 1 : 0));

  // An unordered element decides, whatever follows it.
  double d = nondet_double();
  std::tuple<double, int> u(d, a), v(d, b);
  assert(
    (u <=> v) == (d == d ? std::partial_ordering(a <=> b)
                         : std::partial_ordering::unordered));
}
