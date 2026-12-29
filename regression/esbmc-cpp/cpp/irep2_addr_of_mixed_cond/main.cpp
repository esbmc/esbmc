#include <cassert>

int g[4];
int &elem(int i)
{
  return g[i];
}
bool nondet_bool();

int main()
{
  int a = 0;
  bool c = nondet_bool();

  int *m = &(c ? elem(1) : a);
  *m = 1;
  if (c)
  {
    assert(g[1] == 1);
    assert(a == 0);
  }
  else
  {
    assert(a == 1);
    assert(g[1] == 0);
  }

  int b = 0;
  int *n = &(c ? a : elem(2));
  *n = 2;
  if (c)
  {
    assert(a == 2);
    assert(g[2] == 0);
  }
  else
  {
    assert(g[2] == 2);
    assert(b == 0);
  }
  return 0;
}
