/* --no-slice keeps the initial values of zero and ones in the trace. Writing
   them out for the witness, only to drop them, ran out of memory. */
#include <string.h>
int zero[1UL << 38];
char ones[1UL << 40];
int nondet_int(void);

int main(void)
{
  memset(ones, 1, sizeof ones);
  int x = nondet_int();
  zero[1] = x;
  __ESBMC_assert(zero[1] != 7 || ones[5] != 1, "x is not 7");
  return 0;
}
