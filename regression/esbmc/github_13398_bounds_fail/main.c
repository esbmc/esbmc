#include <assert.h>
#include <stdint.h>

int main(void)
{
  int x = 7;
  int a[2] = {1, 2};
  uintptr_t b[1];
  uintptr_t t = (uintptr_t)&x & ~(uintptr_t)3;
  b[0] = t;
  t = (uintptr_t)a & ~(uintptr_t)3;
  int *q = (int *)b[0];
  q[1] = 3;
}
