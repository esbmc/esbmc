#include <stddef.h>
#include <stdint.h>
struct S
{
  int a;
  int b;
  int c[2];
};
struct S s0, s1;
int main(void)
{
  s0.b = 1;
  s1.b = 2;
  s1.c[1] = 7;
  uintptr_t a = (uintptr_t)&s0;
  if (__VERIFIER_nondet_int())
    a = (uintptr_t)&s1;
  int *p = (int *)(a + offsetof(struct S, b));
  __ESBMC_assert(*p == 1 || *p == 2, "member b of either");
  __ESBMC_assert(p == &s0.b || p == &s1.b, "points at b");
  uintptr_t e = (uintptr_t)&s1.c[1];
  int *q = (int *)(e - 2 * sizeof(int));
  __ESBMC_assert(q == &s1.b && *q == 2, "back to b");
  int *r = (int *)(sizeof(int) + (uintptr_t)&s1.b);
  __ESBMC_assert(r == &s1.c[0], "forward to c[0]");
  return 0;
}
