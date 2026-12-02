#include <assert.h>

unsigned nondet_uint();

int main()
{
  unsigned n = nondet_uint(), i = 0;
  while (i < n && i < 3)
    i++;
  for (int j = 0; j < 3; j++)
    ;
  assert(i <= 3);
  return 0;
}
