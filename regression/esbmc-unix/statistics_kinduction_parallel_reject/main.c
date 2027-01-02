#include <assert.h>

unsigned nondet_uint();

int main()
{
  unsigned n = nondet_uint(), i = 0;
  while (i < n && i < 3)
    i++;
  assert(i <= 3);
  return 0;
}
