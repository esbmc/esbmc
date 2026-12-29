#include <stddef.h>
#include <stdint.h>
struct S
{
  int a;
  int b;
};
struct S s0, s1, s2;
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    uintptr_t a = (uintptr_t)&s0;
    if (__VERIFIER_nondet_int())
      a = (uintptr_t)&s1;
    else if (__VERIFIER_nondet_int())
      a = (uintptr_t)&s2;
    int *p = (int *)(a + offsetof(struct S, b));
    *p = k + 1;
    int *q = (int *)((uintptr_t)&s2.b - sizeof(int));
    *q = k;
  }
  __ESBMC_assert(s0.b + s1.b + s2.b <= 4 + 3 + 2, "last stores");
  return 0;
}
