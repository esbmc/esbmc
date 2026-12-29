/* With a symbolic rounding mode the product takes the hull of the round-up and
 * round-down enclosures, and overflow and underflow may go either way. */
#include <assert.h>

extern int __ESBMC_rounding_mode;
extern int __VERIFIER_nondet_int(void);
extern double __VERIFIER_nondet_double(void);

int main(void)
{
  __ESBMC_rounding_mode = __VERIFIER_nondet_int();
  double x = __VERIFIER_nondet_double();
  double y = __VERIFIER_nondet_double();
  double z = x * y;
  assert(z != x * y);
  return 0;
}
