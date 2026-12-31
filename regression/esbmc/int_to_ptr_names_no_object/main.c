// No registered object need hold the integer: the cast then names none of them,
// and the pointer keeps the integer's address.
#include <stdint.h>

uintptr_t nondet_uptr(void);
_Bool nondet_bool(void);

int main(void)
{
  char a;
  char *pa = &a;
  uintptr_t n = nondet_uptr();
  char *q = (char *)n;
  char *r = nondet_bool() ? q : pa;
  __ESBMC_assert(q != pa || n == (uintptr_t)pa, "names a only at its address");
  __ESBMC_assert(r == pa || (uintptr_t)r == n, "keeps the address");
  return 0;
}
