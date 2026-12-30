#include <cassert>
#include <tuple>
#include <utility>

int nondet_int();

typedef std::tuple<int, long, int, char, int, long, int, int> T8;

struct Loud
{
  int v;
  int *log;
};
bool operator<(const Loud &a, const Loud &b)
{
  ++*a.log;
  return a.v < b.v;
}
bool operator==(const Loud &a, const Loud &b)
{
  ++*a.log;
  return a.v == b.v;
}

int main()
{
  std::tuple<> e1, e2;
  assert(e1 == e2 && !(e1 < e2));

  int a = nondet_int(), b = nondet_int();
  std::tuple<int> s1(a), s2(b);
  assert((s1 < s2) == (a < b));
  assert((s1 == s2) == (a == b));
  s1.swap(s2);
  assert(std::get<0>(s1) == b && std::get<0>(s2) == a);

  T8 zero;
  assert(std::get<0>(zero) == 0 && std::get<7>(zero) == 0);

  T8 x(1, 2, 3, 'c', 5, 6, 7, a), y(1, 2, 3, 'c', 5, 6, 7, b);
  assert((x < y) == (a < b));
  assert((x == y) == (a == b));
  y = x;
  assert(std::get<7>(y) == a && std::get<3>(y) == 'c' && x == y);
  std::get<7>(y) = b;
  assert(std::get<7>(x) == a && std::get<6>(y) == 7);

  // An element is compared only when all earlier ones are equal.
  int log = 0;
  std::tuple<int, Loud> p(a, Loud{1, &log}), q(b, Loud{2, &log});
  bool less = p < q;
  assert(less == (a <= b));
  assert(log == (a == b ? 1 : 0));

  // Elements are assigned in order, through the references.
  int m = 1, n = 2;
  std::tie(m, n) = std::make_tuple(n, m);
  assert(m == 2 && n == 1);
  std::tuple<int &, int &> r(m, n), w(n, m);
  r = w;
  assert(m == 1 && n == 1);
}
