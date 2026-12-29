#include <assert.h>
#include <stdint.h>
_Bool nondet_bool(void);
unsigned nondet_uint(void);

/* p2 is offset from a pointer made from an integer on one branch only; on
 * that branch it still equals buf by address (#10905, #11477). */
int main(void)
{
  uint32_t buf[1];
  unsigned off = nondet_uint();
  __ESBMC_assume(off < 4);
  uint32_t *p1 = buf;
  uint32_t *p2 = nondet_bool() ? (uint32_t *)(uintptr_t)4 + off : buf;
  if ((intptr_t)p1 == (intptr_t)p2)
    assert(p1 == p2);
  return 0;
}
