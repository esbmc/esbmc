/* A pointer written through its integer union member keeps its target (#12813) */
#include <assert.h>

struct S
{
  union
  {
    int *a;
    unsigned long long l;
  } u;
};

int main()
{
  int x = 1, y = 2, z = 3;
  int *p = &x;
  struct S v;
  v.u.l = (unsigned long long)&y;
  *(struct S *)&p = v;
  *p = 6;
  assert(x == 1 && y == 6 && z == 3);
}
