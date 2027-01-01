#include <assert.h>

int nondet_int(void);

int main(void)
{
  int s = nondet_int() & 1;
  s |= 1;
  for (int i = 0; i < 300; i++)
    s = (s * 3) & 0xff;
  assert(s != 0);
  return 0;
}
