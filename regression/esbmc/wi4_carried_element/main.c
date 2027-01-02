// `s` holds `t` next to other stores, and `t` is then reassigned.
#include <assert.h>
#include <stdint.h>

struct h
{
  uintptr_t a[3];
  int k;
};

int main(void)
{
  int x = 7, y = 8;
  uintptr_t t = (uintptr_t)&x & ~(uintptr_t)3;
  struct h s[2];
  s[1].a[1] = 3;
  s[1].a[0] = t;
  s[1].k = 2;
  t = (uintptr_t)&y;
  int *q = (int *)s[1].a[0];
  assert(*q == 7);
}
