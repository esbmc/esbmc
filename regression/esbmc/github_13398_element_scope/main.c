#include <assert.h>
#include <stdint.h>
#define M(p) ((uintptr_t)(p) & ~(uintptr_t)3)
struct W
{
  uintptr_t e[1];
};
int main(void)
{
  int x = 7;
  struct W w;
  struct W *pw = &w;
  {
    uintptr_t a[1];
    a[0] = M(&x);
    struct W t = {{a[0]}};
    *pw = t;
  }
  int *q = (int *)w.e[0];
  assert(*q == 7);
}
