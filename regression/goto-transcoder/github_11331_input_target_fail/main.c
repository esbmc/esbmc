#include <assert.h>
unsigned nondet_uint(void);
int main()
{
  unsigned x = nondet_uint();
  __CPROVER_input("x", x);
  unsigned n = 0;
  while (n < x && n < 3)
    n = n + 1;
  assert(n <= 2);
  return 0;
}
