#include <assert.h>
unsigned nondet_uint();
struct mixed
{
  int *ptr;
  _Bool flag;
  float f;
  unsigned char data[200];
};
int main()
{
  int x = 5;
  struct mixed m = {&x, 1, 1.5f, {0}};
  unsigned char *p = (unsigned char *)&m;
  unsigned i = nondet_uint();
  __ESBMC_assume(i >= 16 && i < 216);
  p[i] = 7;
  assert(p[i] == 7);
  assert(m.flag && m.f == 1.5f);
  assert(m.data[3] == 0);
  return 0;
}
