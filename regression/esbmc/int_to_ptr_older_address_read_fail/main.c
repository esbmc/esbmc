// The integer may be later's address, and the cast then names later.
#include <stdint.h>

char *nondet_ptr(void);
uintptr_t nondet_uptr(void);

int main(void)
{
  char *p = nondet_ptr();
  uintptr_t before = (uintptr_t)p;
  char later;
  char *now = &later;
  uintptr_t n = nondet_uptr();
  char *q = (char *)n;
  __ESBMC_assert(q != now || before != n, "cast");
  return 0;
}
