// esbmc/esbmc#13256: with equal heads, the tails decide the order.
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
  std::tuple<S, int> p(S{1}, 2), q(S{1}, 3);
  assert(p < q);
  assert(q < p);
}
