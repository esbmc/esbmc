// github #13398
#include <assert.h>
#include <stdint.h>

int main(void)
{
  int x = 7, y = 8;
  intptr_t b[1];
  uintptr_t t = (uintptr_t)&x & ~(uintptr_t)3;
  b[0] = (intptr_t)t;
  t = (uintptr_t)&y & ~(uintptr_t)3;
  int *q = (int *)b[0];
  assert(*q == 8);
}
