#include <assert.h>
#include <stdint.h>
struct s { uintptr_t v; };
_Bool nondet_bool(void);
int main(void)
{
  int x = 7, y = 7, z = 5;
  int *q = nondet_bool() ? &x : &y;
  struct s t, tmp, r;
  t.v = (uintptr_t)q;
  tmp = t;
  t.v = (uintptr_t)&z;
  r = tmp;
  assert(*(int *)r.v == 5);
  return 0;
}
