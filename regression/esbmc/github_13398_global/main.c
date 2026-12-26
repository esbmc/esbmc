// github #13398: the reassigned temporary is a global
#include <assert.h>
#include <stdint.h>

uintptr_t t;

int main(void)
{
  int x = 7, y = 8;
  uintptr_t b[1];
  t = (uintptr_t)&x & ~(uintptr_t)3;
  b[0] = t;
  t = (uintptr_t)&y & ~(uintptr_t)3;
  int *q = (int *)b[0];
  assert(*q == 7);
}
