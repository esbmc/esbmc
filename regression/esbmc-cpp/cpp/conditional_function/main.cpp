#include <cassert>

int seven()
{
  return 7;
}

int eight()
{
  return 8;
}

int nine()
{
  return 9;
}

int call(int (*f)())
{
  return f();
}

int call_reference(int (&f)())
{
  return f();
}

int main()
{
  int n = 2;
  int (*f)() = n == 2 ? seven : eight;
  assert(f() == 7);
  assert(call(n == 0 ? seven : n == 1 ? eight : nine) == 9);
  assert((n == 0 ? seven : eight)() == 8);

  assert(call_reference(n == 0 ? seven : eight) == 8);
  int (*g)() = &(n == 0 ? seven : n == 1 ? eight : nine);
  int (&r)() = *g;
  assert(g() == 9 && r() == 9 && &r == g);
  assert((n == 2 ? r : seven)() == 9);
}
