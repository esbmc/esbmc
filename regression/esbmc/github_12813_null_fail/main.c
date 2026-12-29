/* A NULL written through a union member is dereferenced (#12813) */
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
  v.u.a = 0;
  *(struct S *)&p = v;
  *p = 6;
  assert(x == 1);
}
