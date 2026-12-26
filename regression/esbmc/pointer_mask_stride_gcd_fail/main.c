#include <assert.h>
#include <stdint.h>

int main(void)
{
  struct S { short a, b, c; } s[2] = {{1, 2, 3}, {4, 5, 6}};
  uintptr_t t = (uintptr_t)&s[1] & ~(uintptr_t)3;
  short *q = (short *)t;
  assert(*q == 4);
}
