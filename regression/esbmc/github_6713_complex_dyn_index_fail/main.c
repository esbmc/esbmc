#include <assert.h>
unsigned nondet_uint(void);
int main(void)
{
  unsigned i = nondet_uint() % 3;
  _Complex double z[3] = {0};
  _Complex double *p = &z[i];
  *p = 3.0 + 4.0i;
  assert(__imag__ z[1] == 0);
  return 0;
}
