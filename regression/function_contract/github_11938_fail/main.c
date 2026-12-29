/* #11938: a write through a pointer-typed global is outside the clause */
#include <stdlib.h>
int *buf;
int g;
void f(void)
{
  __ESBMC_requires(buf != NULL);
  __ESBMC_assigns(g);
  g = 1;
  *buf = 42;
}
int main(void)
{
  buf = malloc(sizeof(int));
  __ESBMC_assume(buf != NULL);
  *buf = 0;
  f();
  return 0;
}
