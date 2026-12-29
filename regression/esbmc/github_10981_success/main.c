#include <assert.h>
#include <stdint.h>
struct s { uintptr_t v; };
_Bool nondet_bool(void);
int main(void)
{
  int x = 5, y = 5;
  int *q = nondet_bool() ? &x : &y;
  struct s tmp, r;
  {
    struct s t;
    t.v = (uintptr_t)q;
    tmp = t;
  }
  r = tmp;
  assert(*(int *)r.v == 5);
  return 0;
}
