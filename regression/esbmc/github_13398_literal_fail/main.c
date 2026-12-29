// github #13398: the address is carried by an array literal
#include <assert.h>
#include <stdint.h>

int main(void)
{
  int x = 7, y = 8;
  uintptr_t t = (uintptr_t)&x & ~(uintptr_t)3;
  uintptr_t b[2] = {t, 1};
  t = (uintptr_t)&y & ~(uintptr_t)3;
  int *q = (int *)b[0];
  assert(*q == 8);
}
