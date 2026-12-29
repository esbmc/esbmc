#include <assert.h>
unsigned nondet_uint(void);

struct s
{
  int a;
  int b;
  int c[2];
};

static struct s g[4];

int main(void)
{
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 4);
  assert(g[i].a == 0 && g[i].b == 0 && g[i].c[1] == 0);
  return 0;
}
