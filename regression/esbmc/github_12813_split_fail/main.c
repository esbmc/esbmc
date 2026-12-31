/* A pointer written in two halves is not tracked, and must not be dropped (#12813) */
#include <assert.h>

struct S
{
  unsigned lo, hi;
};

int main()
{
  int x = 1, y = 2, z = 3;
  int *p = &x;
  struct S v;
  v.lo = (unsigned long long)&y;
  v.hi = (unsigned long long)&y >> 32;
  *(struct S *)&p = v;
  *p = 6;
  assert(y == 2);
}
