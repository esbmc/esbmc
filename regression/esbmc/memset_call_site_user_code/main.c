#include <stdlib.h>
unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n <= 4);
  char *state = malloc(n + 1);
  __ESBMC_assume(state != NULL);
  state[n + 1] = 0;
  free(state);
  return 0;
}
