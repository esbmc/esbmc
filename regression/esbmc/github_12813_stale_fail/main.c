/* A pointer written in halves over a union's pointer member must not keep the
 * member's old target (#12813) */
#include <assert.h>

struct S
{
  union
  {
    int *a;
    struct
    {
      unsigned lo, hi;
    } h;
  } u;
};
int nondet_int(void);

int main()
{
  int x = 1, y = 2;
  int *p = &x, *q = &x;
  struct S v;
  v.u.a = &y;
  *(struct S *)&q = v;
  *q = 6;
  assert(y == 2);

  v.u.a = &x;
  if (nondet_int())
    v.u.a = &x;
  v.u.h.lo = (unsigned long long)&y;
  v.u.h.hi = (unsigned long long)&y >> 32;
  *(struct S *)&p = v;
  *p = 7;

  unsigned long long n = (unsigned long long)&x;
  *(struct S *)&n = v;
  *(int *)n = 8;
  return 0;
}
