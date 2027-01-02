/* #13478: --array-flattener left a symbolic-length memset unconstrained. */
#include <assert.h>
#include <stdlib.h>
#include <string.h>
unsigned long nondet_ulong(void);
int main(void)
{
  unsigned long n = nondet_ulong();
  if (n < 1 || n > 9)
    return 0;
  char *b = malloc(n);
  if (!b)
    return 0;
  memset(b, 1, n);
  assert(b[0] == 1);
  return 0;
}
