#include <float.h>

extern double __VERIFIER_nondet_double(void);
extern int __VERIFIER_nondet_int(void);

struct S
{
  double v;
};

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > DBL_MAX);
  /* inf - inf is NaN, also once stored to memory (#11955). */
  struct S s = {x - x};
  double arr[2];
  int i = __VERIFIER_nondet_int();
  __ESBMC_assume(i == 0 || i == 1);
  arr[i] = x - x;
  __ESBMC_assert(s.v == s.v, "struct member");
  __ESBMC_assert(arr[i] == arr[i], "array element");
  return 0;
}
