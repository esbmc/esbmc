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
  assert(a == 1);
  return 0;
}
