#include <stdlib.h>
#include <string.h>
unsigned nondet_uint(void);

static void clear_state(char *state, unsigned taps, unsigned block)
{
  memset(state, 0, taps + (block - 1u)); /* wraps when taps = block = 0 */
}

int main(void)
{
  unsigned taps = nondet_uint(), block = nondet_uint();
  __ESBMC_assume(taps <= 4 && block <= 4);
  char *state = malloc(taps + block);
  __ESBMC_assume(state != NULL);
  clear_state(state, taps, block);
  free(state);
  return 0;
}
