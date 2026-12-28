// #8090: a function designator that is a static object's whole initialiser
// decays to &g, as one inside an array or struct initialiser does.
#include <assert.h>

int g(int x)
{
  return x;
}

int h(int x)
{
  return x + 1;
}

int (*p)(int) = g;
int (*q[2])(int) = {g, h};
struct S
{
  int (*f)(int);
} s = {h};

int main(void)
{
  static int (*r)(int) = h;
  assert(p == &g && p(1) == 1);
  assert(q[1](1) == 2);
  assert(s.f(2) == 3);
  assert(r == &h && r(3) == 4);
  return 0;
}
