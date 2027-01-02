/* As llm_loop_invariant_states, but the assertion fails for n == 7. The kept
 * invariants cannot prove it, so they must not report it proved. */
#include <assert.h>

unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  unsigned i = 0, x = 0;

  while (i < n)
  {
    x = x + 2;
    i++;
  }

  assert(x == 2 * n && n != 7);
  return 0;
}
