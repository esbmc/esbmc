#include <stdint.h>
int g[4];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  int s = 0;
  if (i < 4)
    s = *(int *)(base + 4 * i);
  s += *(int *)(base + 4 * i);
  return s;
}
