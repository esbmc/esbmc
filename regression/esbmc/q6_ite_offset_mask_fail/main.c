#include <stdint.h>

int main(void)
{
  _Bool c = __VERIFIER_nondet_bool(), d = __VERIFIER_nondet_bool();
  *(char *)((c ? (uintptr_t)4 : 12) & (d ? (uintptr_t)12 : 6)) = 1;
  return 0;
}
