#include <stdint.h>
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int *w = (int *)(uintptr_t)(i | 16);
  *w = 1;
  return 0;
}
