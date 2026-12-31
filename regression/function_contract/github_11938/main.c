/* #11938: the write through the global pointer is declared */
#include <stdlib.h>
int *buf;
int g;
void f(void)
{
  __ESBMC_requires(buf != NULL);
  __ESBMC_assigns(g, *buf);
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
