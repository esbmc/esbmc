// #11811: the bytes of 1.0f are 0x3f800000, not its value converted to int.
#include <assert.h>
float nondet_float(void);
int main(void)
{
  float f = nondet_float();
  __ESBMC_assume(f == 1.0f);
  unsigned u = *(unsigned *)&f;
  assert(u != 0x3f800000u);
}
