#include <math.h>

extern double __VERIFIER_nondet_double(void);
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x == 0.0 && signbit(x));
  int i = __VERIFIER_nondet_int();
  __ESBMC_assume(i == 0 || i == 1);

  double arr[2];
  arr[i] = x * 1.0;
  double init[2] = {x, 1.0};

  __ESBMC_assert(!signbit(arr[i]), "array element");
  __ESBMC_assert(!signbit(init[0]), "initialised element");
  return 0;
}
