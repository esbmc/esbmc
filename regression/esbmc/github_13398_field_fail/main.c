#include <assert.h>
#include <stdint.h>
struct S
{
  uintptr_t f;
  int g;
};
int main(void)
{
  int x = 7, y = 8;
  uintptr_t b[1];
  struct S s;
  s.f = (uintptr_t)&x & ~(uintptr_t)3;
  b[0] = s.f;
  s.f = (uintptr_t)&y & ~(uintptr_t)3;
  int *q = (int *)b[0];
  assert(*q == 8);
}
