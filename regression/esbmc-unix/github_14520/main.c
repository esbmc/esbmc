#include <pthread.h>

int nondet_int(void);
int g;

void *t(void *arg)
{
  g = 1;
  return 0;
}

int main(void)
{
  pthread_t p;
  int x = nondet_int();
  if (x == 5)
    return 0;
  __ESBMC_assert(x != 5, "x is not 5");
  pthread_create(&p, 0, t, 0);
  int s = g;
  return 0;
}
