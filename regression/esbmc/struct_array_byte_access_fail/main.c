#include <stdlib.h>
unsigned nondet_uint();
struct str
{
  char s[128];
  int n;
};
struct chunk
{
  struct str data[4096];
};

int main()
{
  struct chunk *c = malloc(sizeof(struct chunk));
  __ESBMC_assume(c != 0);
  char *p = c->data[1].s;
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 4);
  p[i] = 'x';
  __ESBMC_assert(p[1] == 'x', "only when i is 1");
  return 0;
}
