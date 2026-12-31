/* p[1] is an input only where i selects it: (0), (1, 7) and (1, 8). */
#include <stdlib.h>
int nondet_int();
int main(void)
{
  int i = nondet_int();
  __ESBMC_assume(i == 0 || i == 1);
  int *p = malloc(2 * sizeof(int));
  p[0] = 7;
  __ESBMC_assert(p[i] != 7 && p[i] != 8, "selected");
  return 0;
}
