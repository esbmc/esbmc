#include <assert.h>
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
    __ESBMC_assume(a != 0);
    p = (char *)a;
  }
  else
  {
    __ESBMC_assume(len <= 4);
    p = malloc(len);
    __ESBMC_assume(p != 0);
  }
  // Taking the size reads no memory, so it is no dereference of p (#11421).
  size_t s = __builtin_object_size(p, 0);
  assert(len == 0 || s == len);
  char c = *p;
  (void)c;
  return 0;
}
