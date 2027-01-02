#include <pthread.h>

int g;

void *t(void *arg)
{
  g = 1;
  g = 2;
  return 0;
}

int main(void)
{
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  int seen = 0;
  if (g == 1)
    seen = 1;
  __ESBMC_assert(!seen, "no intermediate value");
  return 0;
}
