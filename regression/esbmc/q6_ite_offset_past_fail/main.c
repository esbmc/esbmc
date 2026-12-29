#include <stdint.h>

char g[24];

int main(void)
{
  _Bool c = __VERIFIER_nondet_bool();
  *(char *)((uintptr_t)g + (c ? 1 : 28)) = 1;
  return 0;
}
