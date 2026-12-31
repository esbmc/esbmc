// The address of p is read before later is registered, and an integer is made
// a pointer after it: the older read still finds later's address.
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
  if (p == now)
    __ESBMC_assert(before == (uintptr_t)now, "one address");
  __ESBMC_assert(q != now || n == (uintptr_t)now, "cast");
  return 0;
}
