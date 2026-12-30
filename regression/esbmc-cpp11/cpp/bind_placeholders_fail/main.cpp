#include <cassert>
#include <functional>

int nondet_int();

int sub(int a, int b)
{
  return a - b;
}

int main()
{
  using namespace std::placeholders;
  int x = nondet_int();
  __ESBMC_assume(x > 0 && x < 100);
  // _10 is x and _9 is 1, so this is wrong for x == 1 only.
  assert(std::bind(sub, _10, _9)(0, 0, 0, 0, 0, 0, 0, 0, 1, x) != 0);
}
