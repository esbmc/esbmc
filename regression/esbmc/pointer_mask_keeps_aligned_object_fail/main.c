#include <assert.h>
#include <stdint.h>

int main(void)
{
  int x = 7;
  uintptr_t b[1];
  {
    uintptr_t t = (uintptr_t)&x & ~(uintptr_t)3;
    b[0] = t;
  }
  int *q = (int *)b[0];
  assert(*q == 8);
}
