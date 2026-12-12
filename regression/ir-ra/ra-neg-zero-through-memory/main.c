#include <math.h>

extern double __VERIFIER_nondet_double(void);
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x == 0.0 && signbit(x));
  int i = __VERIFIER_nondet_int();
  __ESBMC_assume(i == 0 || i == 1);

  struct
  {
    double v;
    int k;
  } s = {x, i};
  double arr[2];
  arr[i] = x * 1.0;
  double init[2] = {x, 1.0};

  __ESBMC_assert(signbit(s.v), "struct member is -0.0");
  __ESBMC_assert(signbit(arr[i]), "array element is -0.0");
  __ESBMC_assert(signbit(init[0]), "initialised element is -0.0");
  __ESBMC_assert(arr[i] == 0.0, "array element is zero");
  __ESBMC_assert(1.0 / arr[i] == -INFINITY, "1 / -0.0 is -inf");
  return 0;
}
