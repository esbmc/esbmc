// p may be the object malloc returns later, and then has its address.
#include <stdint.h>
#include <stdlib.h>
char *nondet_ptr(void);
int main(void)
{
  char *p = nondet_ptr();
  uintptr_t before = (uintptr_t)p;
  char *later = malloc(1);
  if (!later)
    return 0;
  __ESBMC_assert(before != (uintptr_t)later, "never that address");
  return 0;
}
