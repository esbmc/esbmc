#include <stdint.h>

int g[8];

int main(void)
{
  _Bool c = __VERIFIER_nondet_bool();
  *(char *)((c ? 4 : (uintptr_t)g) + 4) = 1;
  return 0;
}
