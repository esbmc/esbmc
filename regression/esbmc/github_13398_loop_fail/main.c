#include <assert.h>
#include <stdint.h>

int main(void)
{
  int x = 7, y = 8;
  uintptr_t b[2];
  for (int i = 0; i < 2; i++)
  {
    uintptr_t t = (uintptr_t)(i ? &y : &x) & ~(uintptr_t)3;
    b[i] = t;
  }
  int *q = (int *)b[0];
  assert(*q == 8);
}
