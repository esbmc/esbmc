#include <assert.h>

struct S
{
  int a, b;
};

int main()
{
  struct S s;
  s.a = 1;
  s.b = 2;
  assert(s.a + s.b == 3);
  return 0;
}
