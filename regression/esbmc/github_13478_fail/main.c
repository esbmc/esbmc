/* #13478: only the wrong claim about the filled bytes fails. */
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
  assert(b[n - 1] == 2);
  return 0;
}
