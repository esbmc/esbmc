#include <cassert>

struct P
{
  int a;
  int b;
};

struct M
{
  int m;
  int k;
  M(int n) : m(((struct P){n, n + 1}).a), k(((struct P){n, n + 1}).b)
  {
  }
};

int main()
{
  M x(3);
  assert(x.m == 3 && x.k == 4);
  M y(5);
  assert(y.m == 5 && y.k == 6);
  assert(x.m == 3);
  return 0;
}
