/* #13478: a symbolic-length memcpy between two malloc(n) blocks. */
#include <assert.h>
#include <stdlib.h>
#include <string.h>
unsigned long nondet_ulong(void);
int main(void)
{
  unsigned long n = nondet_ulong();
  if (n < 1 || n > 5)
    return 0;
  char *a = malloc(n), *b = malloc(n);
  if (!a || !b)
    return 0;
  a[n - 1] = 7;
  memcpy(b, a, n);
  assert(b[n - 1] == 7);
  return 0;
}
