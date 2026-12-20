/* Regression test: weak enclosure for long double under --ir-ieee.
 *
 * long double matches neither the IEEE double nor single spec, so
 * apply_ieee754_semantics takes its fallback path: the result is a fresh
 * real ra_weak within one ulp of the exact sum, computed from the format.
 *
 * "z != x + y" is false for some inputs whatever the enclosure, so the run
 * ends in VERIFICATION FAILED; the pattern checks that ra_weak is declared.
 */
#include <assert.h>

extern long double __VERIFIER_nondet_long_double(void);

int main(void)
{
  long double x = __VERIFIER_nondet_long_double();
  long double y = __VERIFIER_nondet_long_double();
  long double z = x + y; /* triggers apply_ieee754_semantics -> ra_weak::0 */

  /* Always false in real/integer encoding: z == x+y exactly.
   * Gives a deterministic VERIFICATION FAILED to confirm the run completed. */
  assert(z != x + y);
  return 0;
}
