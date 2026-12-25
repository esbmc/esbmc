#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
int g;
void *t(void *arg)
{
  g = 1;
  return 0;
}
int main(void)
{
  pthread_t h;
  char *p = malloc(4);
  if (!p)
    return 0;
  pthread_create(&h, 0, t, 0);
  int x = g;
  __ESBMC_assert((uintptr_t)p != (uintptr_t)&x, "p is not &x");
  __ESBMC_assert(x == 0, "g is still 0");
  free(p);
  return 0;
}
