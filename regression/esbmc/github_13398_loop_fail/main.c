// github #13398: a counter beside the stored address still bounds its loop
#include <assert.h>
#include <stdint.h>

int main(void)
{
  int x = 7, y = 8;
  uintptr_t b[2];
  uintptr_t t = (uintptr_t)&x & ~(uintptr_t)3;
  b[1] = 0;
  b[0] = t;
  t = (uintptr_t)&y & ~(uintptr_t)3;
  while (b[1] < 3)
    b[1]++;
  int *q = (int *)b[0];
  assert(*q == 8);
}
