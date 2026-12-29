#include <assert.h>
unsigned nondet_uint(void);
int main(void)
{
  unsigned n = nondet_uint();
  unsigned i = 0;
  while (i < n)
    i++;
  assert(i == n);
  return 0;
}
