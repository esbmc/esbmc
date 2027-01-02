// esbmc/esbmc#13256: tuple's operator< compares elements with < alone
// ([tuple.rel]), so an element type that defines only operator< suffices.
#include <cassert>
#include <tuple>

struct S
{
  int v;
};
constexpr bool operator<(const S &a, const S &b)
{
  return a.v < b.v;
}

int main()
{
  std::tuple<S> x(S{1}), y(S{2});
  assert(x < y);
  assert(!(y < x));
  std::tuple<S, int> p(S{1}, 2), q(S{1}, 3);
  assert(p < q);
  assert(!(q < p));
  assert(p <= q && q > p && q >= p);
}
