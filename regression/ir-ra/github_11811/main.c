// #11811: a float's bytes are its bit pattern, and a bits round trip holds.
#include <assert.h>
float nondet_float(void);
unsigned nondet_uint(void);
int main(void)
{
  float one = 1.0f;
  assert(*(unsigned *)&one == 0x3f800000u);

  float minus_one = -1.0f;
  assert(*(int *)&minus_one == -1082130432);

  unsigned u = nondet_uint();
  __ESBMC_assume(u > 0u && u < 0x80000000u);
  float g = *(float *)&u;
  assert(*(unsigned *)&g == u);

  float h = nondet_float();
  assert(*(unsigned *)&h == *(unsigned *)&h);
  return 0;
}
