#include <stddef.h>
#include <stdint.h>
struct S
{
  int a;
  int b;
};
struct S s0, s1;
int main(void)
{
  s0.b = 1;
  s1.b = 2;
  uintptr_t a = (uintptr_t)&s0;
  if (__VERIFIER_nondet_int())
    a = (uintptr_t)&s1;
  int *p = (int *)(a + offsetof(struct S, b));
  __ESBMC_assert(*p == 1, "s1 can be picked");
  return 0;
}
