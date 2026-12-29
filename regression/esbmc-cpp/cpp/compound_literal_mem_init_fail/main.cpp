#include <cassert>

struct P
{
  int a;
  int b;
};

struct M
{
  int m;
  M(int n) : m(((struct P){n, n + 1}).a)
  {
  }
};

int main()
{
  M x(3);
  M y(5);
  assert(y.m == 3);
  return 0;
}
