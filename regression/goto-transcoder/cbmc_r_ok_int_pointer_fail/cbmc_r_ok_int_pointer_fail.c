#include <stdint.h>
#include <stdlib.h>
size_t nondet_size(void);
uintptr_t nondet_uptr(void);
int main(void)
{
  size_t len = nondet_size();
  char *p;
  if (len == 0)
  {
    uintptr_t a = nondet_uptr();
    __CPROVER_assume(a != 0);
    p = (char *)a;
  }
  else
  {
    __CPROVER_assume(len <= 4);
    p = malloc(len);
    __CPROVER_assume(p != 0);
  }
  /* Kani from_raw_parts: (len == 0 && data != NULL) || r_ok(data, len) */
  __CPROVER_assert((len == 0 && p != 0) || __CPROVER_r_ok(p, len + 1), "pointer invalid");
  return 0;
}
