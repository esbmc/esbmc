#include <cassert>

#define a (2)
int nondet_int();

class Sum
{
public:
  int res;

  Sum(int N)
  {
    int i, n = N, sn = 0;

    // sn == (i - 1) * a alone lets the havoc pick any i past n, so the
    // invariant also says where i stops.
    __ESBMC_loop_invariant(
      sn == (i - 1) * a && ((n < 1 && i == 1) || (n >= 1 && i - 1 <= n)));
    for (i = 1; i <= n; i++)
      sn = sn + a;

    res = sn;
  }
};

int N = nondet_int();

int main()
{
  Sum s(N);
  // Wrong for N < 0: the loop does not run and res is 0.
  assert(s.res == N * a);

  return 0;
}
